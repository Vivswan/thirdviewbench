"""thirdviewbench root build over hand-written records, the tier it writes: the tables read back through the store's reader equal the build's own rows, the session ids are the survey's, a rerun changes no byte, a second input adds beside the first.

A write torn at any move leaves a prefix the rerun completes.

Two builds at once both land whole, and tier.yaml carries its selection. Each refusal is
test_root_build_refusals.py's.
"""

import contextlib
import gc
import json
import threading
import weakref
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers.root_build import (
    AGENT,
    CHAT,
    FIRST,
    OTHER_MESSAGES,
    PICK,
    PROMPT,
    RECORDS,
    SECOND,
    SECOND_RECORD,
    SECOND_SESSION,
    SESSIONS,
    assert_no_text,
    build,
    failing_move,
    files_of,
    fresh,
    input_file,
    named,
    plant_sessions,
    plant_trajectories,
    row_for,
    sessions_of,
    stats_of,
    tier_file_bytes,
    trajectories_of,
    write,
)
from pydantic import BaseModel

import thirdviewbench.data.build.build.build as build_module
import thirdviewbench.data.build.build.landing as landing_module
import thirdviewbench.data.build.build.tier as tier_module
from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.build import BuildRecord, BuildReport
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import Drafting, Source
from thirdviewbench.contracts.store import (
    Message,
    SessionRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.build.landing import PART
from thirdviewbench.data.build.folder.listing import Relative
from thirdviewbench.data.build.text.truncation import REFERENCE
from thirdviewbench.data.store import SESSIONS_TABLE, Table
from thirdviewbench.data.survey.rules.rules import message_tokens
from thirdviewbench.data.survey.sources.records import session_id

KEYS = ["run-0001", "run-0002", "run-0003", "chat-0001"]


# The first build's moves in order: the two sources' files, tier.yaml, the two sessions tables, the one tasks table; after the k-th move fails, the first k - 1 are in place.
FIRST_ORDER = [
    f"sources/{AGENT}/source.yaml",
    f"sources/{AGENT}/LICENSE.md",
    f"sources/{CHAT}/source.yaml",
    f"sources/{CHAT}/LICENSE.md",
    "tier.yaml",
    f"sources/{AGENT}/sessions.parquet",
    f"sources/{CHAT}/sessions.parquet",
    f"sources/{AGENT}/tasks.parquet",
]


# The additive build's two moves: the agentic source's sessions table, then its tasks table; tier.yaml stays as it was.
SECOND_ORDER = [
    f"sources/{AGENT}/sessions.parquet",
    f"sources/{AGENT}/tasks.parquet",
]


# The records' token counts under o200k_base as the repository's counter gives them, which the rows carry.
COUNTS = {
    "run-0001": 157,
    "run-0002": 127,
    "run-0003": 134,
    "chat-0001": 136,
    "run-0004": 133,
}


# A research source as a record names it, for the one session of the tests that carries a domain.
RESEARCH = {
    "pillar": "research",
    "family": "research",
    "source_url": "https://example.com/papers",
    "license": "CC-BY-4.0",
    "tier": "public",
    "name": "example-research",
    "license_text": "# License\n\nThe sessions under this source are hand-written examples for the tests, offered under CC-BY-4.0.\n",
}


def sessions_only() -> list[dict[str, Any]]:
    """The committed records without their trajectory: the sessions phase's input."""

    records = fresh()
    for record in records:
        record["trajectory"] = None

    return records


def declared_of(root: Path) -> TierFile:
    """The tier's tier.yaml parsed."""

    return TierFile.model_validate(yaml.safe_load((root / "tier.yaml").read_bytes()))


def own_record(key: str, text: str) -> dict[str, Any]:
    """A session of the agentic source with a trajectory of its own, which no other input has to come first for."""

    return {
        **SECOND_RECORD,
        "source_id": key,
        "messages": [
            PROMPT,
            {
                "role": "user",
                "text": text,
                "tool_calls": [],
                "kind": "human",
                "provenance": "recorded",
            },
            {
                "role": "assistant",
                "text": "done.txt",
                "tool_calls": [],
                "kind": "assistant",
                "provenance": "recorded",
            },
        ],
        "trajectory": SECOND_RECORD["trajectory"],
    }


def test_the_written_tier_holds_the_builds_own_rows_and_the_report_names_its_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the tables read back through the store's reader against the rows the build made in memory, each session's id against the survey's id over the same messages, the trajectory row's session among the sessions.

    tier.yaml against the records' tokenizer and the flags.
    """

    code, out, err, report = build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    files = files_of(root)

    assert (code, err) == (0, [])
    assert out == [
        f"source 1 of 2: 3 session(s) written, 0 already present, 1 trajectory(ies) written, 0 rewritten, {report.sources[AGENT].bytes_written} byte(s)",
        f"source 2 of 2: 1 session(s) written, 0 already present, 0 trajectory(ies) written, 0 rewritten, {report.sources[CHAT].bytes_written} byte(s)",
        "tier.yaml: in place",
        f"next: thirdviewbench root embed {root}, which fills each source's embeddings.parquet",
    ]
    assert sorted(files) == [
        f"sources/{AGENT}/LICENSE.md",
        f"sources/{AGENT}/sessions.parquet",
        f"sources/{AGENT}/source.yaml",
        f"sources/{AGENT}/tasks.parquet",
        f"sources/{CHAT}/LICENSE.md",
        f"sources/{CHAT}/sessions.parquet",
        f"sources/{CHAT}/source.yaml",
        "tier.yaml",
    ]
    for source in (AGENT, CHAT):
        assert report.sources[source].bytes_written == sum(
            len(data)
            for path, data in files.items()
            if path.startswith(f"sources/{source}/")
        )

    assert report.hashes == {
        AGENT: dict(zip(KEYS[:3], SESSIONS[:3], strict=True)),
        CHAT: {KEYS[3]: SESSIONS[3]},
    }
    agent_rows = sessions_of(root, AGENT)
    assert agent_rows == [row_for(record) for record in RECORDS[:3]]
    assert [row.session_sha256 for row in agent_rows] == SESSIONS[:3]
    assert [
        session_id(BuildRecord.model_validate(record).messages) for record in RECORDS
    ] == SESSIONS
    assert [
        (row.source_id, row.tokens, row.turns, row.human_turns) for row in agent_rows
    ] == [
        ("run-0001", 157, 7, 2),
        ("run-0002", 127, 3, 1),
        ("run-0003", 134, 3, 1),
    ]
    (chat_row,) = sessions_of(root, CHAT)
    assert chat_row.model_dump(exclude={"messages"}) == {
        "source": CHAT,
        "session_sha256": SESSIONS[3],
        "source_id": "chat-0001",
        "raw_session_sha256": None,
        "repo_sha256": None,
        "session_model": None,
        "domain": None,
        "task_kind": "chat",
        "language": "en",
        "tokens": 136,
        "tool_outputs_truncated": 0,
        "tokens_dropped": 0,
        "turns": 3,
        "human_turns": 1,
        "dictated_format": True,
        "own_format_instruction": False,
    }
    assert [
        (
            message.role,
            message.text,
            message.cut,
            [call.model_dump() for call in message.tool_calls],
        )
        for message in agent_rows[0].messages[1:4]
    ] == [
        ("user", "List the files here. One per line, no prose.", None, []),
        ("assistant", "", None, [{"name": "ls", "arguments_json": '{"path":"."}'}]),
        ("tool", "a.txt\nb.txt", None, []),
    ]

    (trajectory,) = trajectories_of(root, AGENT)
    assert (trajectory.source, trajectory.session_sha256) == (AGENT, SESSIONS[0])
    assert [query.model_dump() for query in trajectory.queries] == [
        {
            "prompt": "And the scripts folder.",
            "kind": "normal",
            "author": {"kind": "human", "model": None},
            "facts": [
                {
                    "text": "One file per line.",
                    "author": {"kind": "dataset", "model": None},
                },
                {
                    "text": "No prose around the list.",
                    "author": {"kind": "human", "model": None},
                },
            ],
        },
        {
            "prompt": "And the tests folder.",
            "kind": "normal",
            "author": {
                "kind": "model",
                "model": {
                    "id": "example-model",
                    "reasoning": "medium",
                    "scores": [{"scorer": "decider-model", "score": 0.91}],
                },
            },
            "facts": [
                {
                    "text": "One file per line.",
                    "author": {
                        "kind": "model",
                        "model": {
                            "id": "example-model",
                            "reasoning": "medium",
                            "scores": [{"scorer": "decider-model", "score": 0.88}],
                        },
                    },
                }
            ],
        },
    ]

    declared = declared_of(root)
    assert declared.drafting == Drafting.model_validate(RECORDS[0]["tier"]["drafting"])
    assert (
        declared.seed,
        declared.tokenizer,
        declared.tool_output_truncation,
        declared.drafted_truncation,
    ) == (7, "o200k_base", REFERENCE, REFERENCE)
    assert (
        declared.calibration_sha256,
        declared.embedder,
        declared.near_duplicate,
        declared.continuations,
        declared.splits,
        declared.selection,
        declared.queues_sha256,
    ) == (None, None, None, None, {}, None, None)
    assert files["tier.yaml"] == tier_file_bytes()

    source = Source.model_validate(yaml.safe_load(files[f"sources/{CHAT}/source.yaml"]))
    assert source.root.model_dump() == {
        "pillar": "chat",
        "family": "chat",
        "source_url": "https://example.com/chats",
        "license": "CC-BY-4.0",
        "tier": "public",
    }
    assert (
        files[f"sources/{CHAT}/LICENSE.md"].decode()
        == RECORDS[3]["source"]["license_text"]
    )
    assert not any(path.endswith(PART) for path in files)


def test_a_research_session_carries_its_domain_to_its_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a research session's domain, the one survey fact the pillar gates, written to its row with the other two; a coding or chat session carrying one is REFUSALS' not_a_record."""

    research = {
        **RECORDS[1],
        "source": RESEARCH,
        "source_id": "paper-0001",
        "domain": "physics",
        "messages": [
            RECORDS[1]["messages"][0],
            {
                **RECORDS[1]["messages"][1],
                "text": "Which paper measured the effect first?",
            },
            {**RECORDS[1]["messages"][2], "text": "The 1998 one."},
        ],
    }
    records = input_file(tmp_path, [*fresh(), research])

    code, out, err, report = build(tmp_path, records, capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert out[2].startswith("source 3 of 3: 1 session(s) written")
    root = tmp_path / "data" / "public"
    (row,) = sessions_of(root, RESEARCH["name"])
    assert (row.domain, row.task_kind, row.language, row.session_model) == (
        "physics",
        "session",
        "en",
        "example-model",
    )
    assert [row.domain for row in sessions_of(root, AGENT)] == [None, None, None]


# A repository's hash as a pick's summary holds it, hand-written in the hash's 64 hex digits.
REPO_SHA256 = "0123456789abcdef" * 4


def test_a_picked_session_carries_its_repo_sha256_to_its_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the repository hash a pick carries, written from the record's pick onto its row; a session from no pick, a reader's own among them, carries None."""

    picked = {**RECORDS[1], "picked": {**PICK, "repo_sha256": REPO_SHA256}}
    records = input_file(tmp_path, [RECORDS[0], picked, RECORDS[2], RECORDS[3]])

    code, _, err, report = build(tmp_path, records, capsys)

    assert (code, err, report.problems) == (0, [], [])
    root = tmp_path / "data" / "public"
    assert [row.repo_sha256 for row in sessions_of(root, AGENT)] == [
        None,
        REPO_SHA256,
        None,
    ]
    assert [row.repo_sha256 for row in sessions_of(root, CHAT)] == [None]


def test_a_tier_yaml_takes_its_drafting_from_the_first_input_that_says_it_and_holds_the_next_to_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a sessions-only input carries no drafting record, and the trajectory input after it carries its drafters'.

    tier.yaml takes that record from the first input that says it, as it takes the splits,
    and holds every later input to it.
    """

    records = sessions_only()
    for record in records:
        del record["tier"]["drafting"]

    code, _, err, _ = build(tmp_path, input_file(tmp_path, records), capsys)
    root = tmp_path / "data" / "public"

    assert (code, err, declared_of(root).drafting) == (0, [], None)

    code, _, err, _ = build(tmp_path, input_file(tmp_path, fresh()), capsys)

    assert (code, err) == (0, [])
    assert declared_of(root).drafting == Drafting.model_validate(
        fresh()[0]["tier"]["drafting"]
    )

    other = fresh()
    for record in other:
        record["tier"]["drafting"]["scorers"] = ["other-scorer"]
    code, _, _, report = build(tmp_path, input_file(tmp_path, other), capsys)

    assert code == 1
    assert [(problem.name, problem.detail) for problem in report.problems] == [
        (
            "tier_disagrees",
            "tier.yaml says otherwise than the records' tier facts under the folder",
        )
    ]


def test_records_in_hand_write_the_same_bytes_as_the_file(tmp_path: Path) -> None:
    """What would drift silently: the pipeline's in-process call and the CLI's file share one code path, so the two inputs write byte-identical tiers, the Parquet tables included, and the same report but for the folder and the time."""

    (tmp_path / "data").mkdir()
    (tmp_path / "other").mkdir()
    by_file = write(FIRST, tmp_path / "data" / "public")
    by_record = write(
        [BuildRecord.model_validate(record) for record in RECORDS],
        tmp_path / "other" / "public",
    )

    assert files_of(tmp_path / "data" / "public") == files_of(
        tmp_path / "other" / "public"
    )
    assert files_of(tmp_path / "data" / "public") != {}
    assert (by_file.sources, by_file.hashes, by_file.problems) == (
        by_record.sources,
        by_record.hashes,
        [],
    )


def test_a_rerun_changes_no_byte_and_rewrites_no_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the content names make a second run over the same records a no-op, said as such, every file's inode and time untouched, no table rewritten, every session reported present and its id still given."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    stats = stats_of(root)

    code, out, err, report = build(tmp_path, FIRST, capsys)

    assert (code, err) == (0, [])
    assert files_of(root) == before
    assert stats_of(root) == stats
    assert out[:2] == [
        "source 1 of 2: 0 session(s) written, 3 already present, 0 trajectory(ies) written, 0 rewritten, 0 byte(s)",
        "source 2 of 2: 0 session(s) written, 1 already present, 0 trajectory(ies) written, 0 rewritten, 0 byte(s)",
    ]
    assert report.hashes[AGENT]["run-0002"] == SESSIONS[1]


def test_a_second_input_adds_beside_the_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a later input adds its row and its trajectory, rewriting those two tables alone.

    Every other file stays byte and inode as it was.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    stats = stats_of(root)
    agent_before = sessions_of(root, AGENT)
    (first_trajectory,) = trajectories_of(root, AGENT)

    code, _, err, report = build(tmp_path, SECOND, capsys)
    after = files_of(root)

    assert (code, err) == (0, [])
    rewritten = set(SECOND_ORDER)
    assert report.sources[AGENT].model_dump() == {
        "sessions_written": 1,
        "sessions_present": 0,
        "sessions_refused": 0,
        "trajectories_written": 1,
        "trajectories_rewritten": 0,
        "bytes_written": len(after[SECOND_ORDER[0]]) + len(after[SECOND_ORDER[1]]),
    }
    assert {path: data for path, data in after.items() if path not in rewritten} == {
        path: data for path, data in before.items() if path not in rewritten
    }
    assert {
        path: stat for path, stat in stats_of(root).items() if path not in rewritten
    } == {path: stat for path, stat in stats.items() if path not in rewritten}
    assert all(after[path] != before[path] for path in rewritten)

    assert sessions_of(root, AGENT) == [*agent_before, row_for(SECOND_RECORD)]
    first, second = trajectories_of(root, AGENT)
    assert first == first_trajectory
    assert second.session_sha256 == SECOND_SESSION


def test_tier_yaml_is_written_once_and_left_as_it_is_by_a_later_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: tier.yaml rewritten on every build, its inode moving under a reader, or a second input under the same flags refused against it; the second input leaves it byte and inode as the first wrote it."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    stat = stats_of(root)["tier.yaml"]

    code, _, err, report = build(tmp_path, SECOND, capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert (root / "tier.yaml").read_bytes() == tier_file_bytes()
    assert stats_of(root)["tier.yaml"] == stat


def torn_table(monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
    """The store's writer, as the landing calls it, leaving a few bytes in the part of the table whose path ends so and failing for no space, every other write as it is."""

    real = landing_module.write_rows

    def failing(path: Path, table: object, rows: object) -> int:
        if not str(path).endswith(ending):
            return real(path, table, rows)

        path.write_bytes(b"torn bytes")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(landing_module, "write_rows", failing)


def test_a_tier_yaml_write_that_fails_part_way_leaves_the_old_tier_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a write that ends after a few bytes at tier.yaml must leave the tier as it was, no part file among its files, where a live write would leave a torn file; the input says a split, so tier.yaml is written."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    stats = stats_of(root)
    real = Path.write_bytes

    def failing(self: Path, data: bytes) -> int:
        if "tier.yaml." not in str(self) or not str(self).endswith(PART):
            return real(self, data)

        real(self, data[:12])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", failing)
    with_split = {
        **SECOND_RECORD,
        "tier": {**SECOND_RECORD["tier"], "splits": {"dev": [SESSIONS[0]]}},
    }
    with pytest.raises(OSError, match="No space left"):
        write([BuildRecord.model_validate(with_split)], root)
    monkeypatch.undo()

    assert files_of(root) == before
    assert stats_of(root) == stats


def test_a_table_write_that_fails_part_way_leaves_the_old_tier_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the store's writer failing inside a rewrite of the sessions table leaves the run's part, or a torn table, under the tier; the run takes its part back and the tier stands as it was."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    stats = stats_of(root)
    torn_table(monkeypatch, PART)

    with pytest.raises(OSError, match="No space left"):
        write(SECOND, root)

    assert files_of(root) == before
    assert stats_of(root) == stats


def test_a_first_write_that_fails_leaves_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: a first build whose first table cannot be written takes back the folders it made, so nothing stands where the tier was to be, while the data folder it was given stays."""

    root = tmp_path / "data" / "public"
    root.parent.mkdir()
    torn_table(monkeypatch, PART)

    with pytest.raises(OSError, match="No space left"):
        write(FIRST, root)

    assert not root.exists()
    assert (tmp_path / "data").is_dir()


def test_a_stored_row_reserves_its_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a key resubmitted with other messages gaining a second row, where the stored row holds the key as another session; a later input beside it lands."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)

    other = input_file(tmp_path, [{**RECORDS[1], "messages": OTHER_MESSAGES}])
    code, _, err, report = build(tmp_path, other, capsys)
    assert code == 1
    assert named(report) == [(1, AGENT, "run-0002", "key_taken")]
    assert report.problems[0].detail == (
        "the stored row holds this source id as another session"
    )
    assert files_of(root) == before
    assert_no_text(report, err)

    code, _, err, report = build(tmp_path, SECOND, capsys)
    assert (code, err, report.problems) == (0, [], [])
    assert len(trajectories_of(root, AGENT)) == 2


def test_the_same_content_under_two_keys_stores_one_row_and_counts_no_presence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: two records of one source with the same messages and fields are one session, stored once under the first key, reported with its id under both, and counted neither as written twice nor as present on a fresh folder."""

    lines = [*fresh(), {**RECORDS[1], "source_id": "run-0005"}]
    root = tmp_path / "data" / "public"

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, err) == (0, [])
    assert report.sources[AGENT].model_dump() == {
        "sessions_written": 3,
        "sessions_present": 0,
        "sessions_refused": 0,
        "trajectories_written": 1,
        "trajectories_rewritten": 0,
        "bytes_written": report.sources[AGENT].bytes_written,
    }
    assert report.hashes[AGENT]["run-0005"] == SESSIONS[1]
    assert [row.source_id for row in sessions_of(root, AGENT)] == [
        "run-0001",
        "run-0002",
        "run-0003",
    ]


def test_the_folders_a_failed_run_made_are_taken_back_but_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: a run that fails under a data folder that was already there removes only what it made, never the folder it was given."""

    data = tmp_path / "data"
    data.mkdir()
    marker = data / "README.md"
    marker.write_bytes(b"# Tiers\n")
    real = Path.write_bytes

    def failing(self: Path, content: bytes) -> int:
        if str(self).endswith(PART):
            raise OSError(28, "No space left on device")

        return real(self, content)

    monkeypatch.setattr(Path, "write_bytes", failing)
    with pytest.raises(OSError, match="No space left"):
        write(FIRST, data / "public")

    assert [path.name for path in data.iterdir()] == ["README.md"]


@pytest.mark.parametrize("at", range(1, len(FIRST_ORDER) + 1))
def test_a_first_build_failing_at_any_move_leaves_a_prefix_the_rerun_completes(
    at: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: the moves go source files, tier.yaml, sessions tables, tasks tables, so every prefix is whole files in that order, never a torn one or a part.

    The rerun writes the tier a clean run writes, byte for byte.
    """

    root = tmp_path / "data" / "public"
    reference = tmp_path / "reference" / "public"
    root.parent.mkdir()
    reference.parent.mkdir()
    write(FIRST, reference)
    failing_move(monkeypatch, at)
    with pytest.raises(OSError, match="Input/output"):
        write(FIRST, root)
    monkeypatch.undo()

    if at == 1:
        assert not root.exists()
    else:
        assert sorted(files_of(root)) == sorted(FIRST_ORDER[: at - 1])
        assert all(
            files_of(root)[path] == files_of(reference)[path]
            for path in FIRST_ORDER[: at - 1]
        )

    report = write(FIRST, root)
    assert report.problems == []
    assert files_of(root) == files_of(reference)


@pytest.mark.parametrize("at", range(1, len(SECOND_ORDER) + 1))
def test_an_additive_build_failing_at_any_move_leaves_a_prefix_the_rerun_completes(
    at: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: on a built tier the two moves go sessions table, tasks table, so a failure leaves the old tier or whole files a rerun completes."""

    root = tmp_path / "data" / "public"
    reference = tmp_path / "reference" / "public"
    root.parent.mkdir()
    reference.parent.mkdir()
    write(FIRST, root)
    write(FIRST, reference)
    before = files_of(root)
    write(SECOND, reference)
    failing_move(monkeypatch, at)
    with pytest.raises(OSError, match="Input/output"):
        write(SECOND, root)
    monkeypatch.undo()

    after = files_of(root)
    assert sorted(after) == sorted(before)
    assert [path for path in SECOND_ORDER if after[path] != before[path]] == (
        SECOND_ORDER[: at - 1]
    )
    assert not any(path.endswith(PART) for path in after)

    report = write(SECOND, root)
    assert report.problems == []
    assert files_of(root) == files_of(reference)


def test_a_stale_part_file_under_the_tier_is_left_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a staging name another run or hand left must never be taken for this run's and consumed or removed, so each run stages under a name of its own."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    stale = {
        root / f"tier.yaml{PART}": b"stale tier\n",
        root / "sources" / AGENT / f"sessions.parquet{PART}": b"stale table\n",
    }
    for path, content in stale.items():
        path.write_bytes(content)

    code, _, err, report = build(tmp_path, SECOND, capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert {path: path.read_bytes() for path in stale} == stale
    assert (root / "tier.yaml").read_bytes() != b"stale tier\n"


def test_a_new_key_for_a_stored_session_passes_with_the_stored_facts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the control for the new-key refusals: the same session under a new key with the row's own session model and token count is present, not written, and reported under the new key."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)

    code, _, err, report = build(
        tmp_path,
        input_file(tmp_path, [{**RECORDS[1], "source_id": "other-key"}]),
        capsys,
    )

    assert (code, err) == (0, [])
    assert files_of(root) == before
    assert (
        report.sources[AGENT].sessions_written,
        report.sources[AGENT].sessions_present,
    ) == (0, 1)
    assert report.hashes == {AGENT: {"other-key": SESSIONS[1]}}


def test_a_session_whose_row_went_is_known_by_the_key_that_brings_it_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a session's facts live in its one row, so once the row went its old key names nothing, and a session brought back under a new key is known by that key alone."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    plant_sessions(
        root,
        AGENT,
        [row for row in sessions_of(root, AGENT) if row.session_sha256 != SESSIONS[1]],
    )
    restorer = {**RECORDS[1], "source_id": "other-key"}

    code, _, err, report = build(
        tmp_path, input_file(tmp_path, [restorer, SECOND_RECORD]), capsys
    )

    assert (code, err, report.problems) == (0, [], [])
    rows = {row.session_sha256: row.source_id for row in sessions_of(root, AGENT)}
    assert rows == {
        SESSIONS[0]: "run-0001",
        SESSIONS[2]: "run-0003",
        SESSIONS[1]: "other-key",
        SECOND_SESSION: "run-0004",
    }
    assert report.sources[AGENT].model_dump() == {
        "sessions_written": 2,
        "sessions_present": 0,
        "sessions_refused": 0,
        "trajectories_written": 1,
        "trajectories_rewritten": 0,
        "bytes_written": report.sources[AGENT].bytes_written,
    }


@pytest.mark.parametrize("changed", [False, True])
def test_a_missing_trajectory_row_is_restored_as_the_input_brings_it(
    changed: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the trajectory's row gone, the trajectory comes back as the input brings it, the same queries or other ones, and tier.yaml stays as it was."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (trajectory,) = trajectories_of(root, AGENT)
    declared = root / "tier.yaml"
    declared_bytes = declared.read_bytes()
    plant_trajectories(root, AGENT, [])
    lines = fresh()
    if changed:
        lines[0]["trajectory"]["queries"][0]["prompt"] = "And the lib folder."

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, err, report.problems) == (0, [], [])
    (restored,) = trajectories_of(root, AGENT)
    assert (restored == trajectory) is not changed
    assert restored.queries[0].prompt == lines[0]["trajectory"]["queries"][0]["prompt"]
    assert declared.read_bytes() == declared_bytes
    assert report.sources[AGENT].trajectories_written == 1


def test_a_session_brought_with_other_queries_rewrites_its_trajectory_row_in_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a session's trajectory resubmitted with other queries kept the stored row as it was; the row is rewritten in place, counted as rewritten, and the same input again rewrites nothing."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (stored,) = trajectories_of(root, AGENT)
    lines = fresh()
    lines[0]["trajectory"]["queries"][0]["prompt"] = "And the lib folder."

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert out[0].startswith(
        "source 1 of 2: 0 session(s) written, 3 already present, 0 trajectory(ies) written, 1 rewritten"
    )
    (rewritten,) = trajectories_of(root, AGENT)
    assert rewritten.session_sha256 == stored.session_sha256
    assert rewritten.queries[0].prompt == "And the lib folder."
    assert rewritten.queries[1:] == stored.queries[1:]
    assert report.sources[AGENT].trajectories_rewritten == 1

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert out[0].startswith(
        "source 1 of 2: 0 session(s) written, 3 already present, 0 trajectory(ies) written, 0 rewritten, 0 byte(s)"
    )
    assert trajectories_of(root, AGENT) == [rewritten]


def meeting(monkeypatch: pytest.MonkeyPatch, writers: int) -> None:
    """The writers held at the lock's door until all stand there, and met again after each read while nothing holds one of them at the door: under the lock the first waits alone and goes on, the next finds the barrier broken and reads afresh."""

    door = threading.Barrier(writers)
    met = threading.Barrier(writers)
    real_locked = build_module.locked
    real_read = build_module.read_tier

    @contextlib.contextmanager
    def at_the_door(folder: Path, place: str) -> Generator[None]:
        door.wait(timeout=30)
        with real_locked(folder, place):
            yield

    def read_then_meet(given: GivenFolder) -> tier_module.Tier:
        tier = real_read(given)
        with contextlib.suppress(threading.BrokenBarrierError):
            met.wait(timeout=1)

        return tier

    monkeypatch.setattr(build_module, "locked", at_the_door)
    monkeypatch.setattr(build_module, "read_tier", read_then_meet)


def test_two_builds_at_the_tier_at_once_both_land_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: two builds planning against one earlier tier each rewrite the same two tables, the agentic source's sessions and tasks tables, and neither touches tier.yaml, whose facts both inputs repeat.

    The last move would be losing the other's rows while both report success; the lock makes the second wait and read the first's result.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    declared = root / "tier.yaml"
    before = (declared.read_bytes(), declared.stat().st_ino)
    third = tmp_path / "input" / "third.jsonl"
    third.parent.mkdir(exist_ok=True)
    third.write_text(
        json.dumps(
            {
                **SECOND_RECORD,
                "source_id": "run-0005",
                "messages": [
                    PROMPT,
                    {
                        "role": "user",
                        "text": "Show the lib folder.",
                        "tool_calls": [],
                        "kind": "human",
                        "provenance": "recorded",
                    },
                    {
                        "role": "assistant",
                        "text": "lib_a.py",
                        "tool_calls": [],
                        "kind": "assistant",
                        "provenance": "recorded",
                    },
                ],
                "trajectory": SECOND_RECORD["trajectory"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    meeting(monkeypatch, 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(write, SECOND, root), pool.submit(write, third, root)]
        reports = [future.result(timeout=60) for future in futures]

    assert [report.problems for report in reports] == [[], []]
    assert [report.sources[AGENT].trajectories_written for report in reports] == [1, 1]
    assert (declared.read_bytes(), declared.stat().st_ino) == before
    trajectories = trajectories_of(root, AGENT)
    assert len({row.session_sha256 for row in trajectories}) == len(trajectories) == 3
    assert sorted(row.source_id for row in sessions_of(root, AGENT)) == [
        "run-0001",
        "run-0002",
        "run-0003",
        "run-0004",
        "run-0005",
    ]


def test_builds_started_together_on_a_missing_root_land_one_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: a lock on the tier itself goes with the empty root a refused first build removes, so later writers lock fresh folders and publish over each other; the data folder's lock holds four writers one at a time."""

    data = tmp_path / "data"
    data.mkdir()
    root = data / "public"
    folder = tmp_path / "input"
    folder.mkdir()
    inputs = {
        "first": FIRST,
        "fourth": folder / "fourth.jsonl",
        "fifth": folder / "fifth.jsonl",
        "broken": folder / "broken.jsonl",
    }
    inputs["fourth"].write_text(
        json.dumps(own_record("run-0006", "Show the lib folder.")) + "\n"
    )
    inputs["fifth"].write_text(
        json.dumps(own_record("run-0007", "Show the bin folder.")) + "\n"
    )
    inputs["broken"].write_text("{\n")
    meeting(monkeypatch, len(inputs))

    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        futures = {
            name: pool.submit(write, path, root) for name, path in inputs.items()
        }
        reports = {name: future.result(timeout=60) for name, future in futures.items()}

    assert named(reports.pop("broken")) == [(1, None, None, "not_a_record")]
    assert [report.problems for report in reports.values()] == [[], [], []]
    trajectories = trajectories_of(root, AGENT)
    assert len({row.session_sha256 for row in trajectories}) == len(trajectories) == 3
    assert sorted(row.source_id for row in sessions_of(root, AGENT)) == [
        "run-0001",
        "run-0002",
        "run-0003",
        "run-0006",
        "run-0007",
    ]


def test_two_tiers_beside_each_other_built_at_once_never_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: two builds of sibling tiers each read the other's folder before either wrote, so both publish the same sessions; under the data folder's lock the second reads the first's sessions table and refuses every session."""

    data = tmp_path / "data"
    data.mkdir()
    meeting(monkeypatch, 2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            name: pool.submit(write, FIRST, data / name)
            for name in ("public", "personal")
        }
        reports = {name: future.result(timeout=60) for name, future in futures.items()}

    clean = [name for name, report in reports.items() if not report.problems]
    assert len(clean) == 1
    refused = reports[next(name for name in reports if name not in clean)]
    assert [problem.name for problem in refused.problems] == ["session_elsewhere"] * 4
    assert refused.problems[0].detail == f"its session is in the tier {clean[0]}"
    assert sorted(path.name for path in data.iterdir()) == clean


def misleading_schedule(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """The schedule that misled a writer reading the root's path outside the lock, hooked at the valid writer's two stats of the root.

    The first stat, whether the root is there, waits until the refused writer has made it; the
    second, whether it is a folder, until that writer removed it, which makes it only once the
    valid one looked.
    """

    valid_looked = threading.Event()
    root_made = threading.Event()
    root_gone = threading.Event()
    real_made = build_module.made_folders
    real_remove = build_module.remove_empty
    real_stat = Path.stat
    looked = {"stats": 0}

    def refused_makes_after_the_valid_looked(folder: Path) -> list[Path]:
        if threading.current_thread().name != "refused" or folder != root:
            return real_made(folder)

        valid_looked.wait(timeout=1)
        made = real_made(folder)
        root_made.set()

        return made

    def refused_removes_then_says(made: list[Path]) -> None:
        real_remove(made)
        if threading.current_thread().name == "refused":
            root_gone.set()

    def valid_stats_once_the_root_is_made_then_once_it_is_gone(
        self: Path, **kwargs: bool
    ) -> object:
        if threading.current_thread().name == "valid" and self == root:
            looked["stats"] += 1
            if looked["stats"] == 1:
                valid_looked.set()
                root_made.wait(timeout=1)
            elif looked["stats"] == 2:
                root_gone.wait(timeout=1)

        return real_stat(self, **kwargs)

    monkeypatch.setattr(
        build_module, "made_folders", refused_makes_after_the_valid_looked
    )
    monkeypatch.setattr(build_module, "remove_empty", refused_removes_then_says)
    monkeypatch.setattr(
        Path, "stat", valid_stats_once_the_root_is_made_then_once_it_is_gone
    )


def written_in_threads(root: Path, inputs: dict[str, Path]) -> dict[str, object]:
    """Each input written to the root in a thread of its name, started in order: the report, or the error that ended the thread."""

    outcomes: dict[str, object] = {}

    def writer(name: str, records: Path) -> None:
        try:
            outcomes[name] = write(records, root)
        except Exception as error:  # noqa: BLE001
            outcomes[name] = error

    threads = [
        threading.Thread(target=writer, args=(name, records), name=name)
        for name, records in inputs.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    return outcomes


def test_a_valid_build_paused_between_its_path_checks_is_not_misled_by_a_refused_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: a refused writer makes and removes its empty root while a valid writer stands between its two reads of the root's path, which then takes the missing root for a file; under the lock the schedule is harmless."""

    data = tmp_path / "data"
    data.mkdir()
    root = data / "public"
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{\n")
    misleading_schedule(monkeypatch, root)

    outcomes = written_in_threads(root, {"valid": FIRST, "refused": broken})
    monkeypatch.undo()

    assert isinstance(outcomes["valid"], BuildReport), outcomes["valid"]
    assert outcomes["valid"].problems == []
    assert (
        sum(counts.sessions_written for counts in outcomes["valid"].sources.values())
        == 4
    )
    assert isinstance(outcomes["refused"], BuildReport)
    assert named(outcomes["refused"]) == [(1, None, None, "not_a_record")]
    assert len(sessions_of(root, AGENT)) == 3


def test_a_tier_yaml_naming_a_dev_split_is_built_with_the_split_and_its_trajectories_together(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A records file whose tier facts name a dev split builds a tier whose tier.yaml carries the split beside the trajectories it names.

    The file was once built with its trajectories empty first, which the split's own rule
    refused as an uncaught report.
    """

    records = fresh()
    for record in records:
        record["tier"]["splits"] = {"dev": [SESSIONS[0]]}

    code, _, err, report = build(tmp_path, input_file(tmp_path, records), capsys)

    assert (code, err, report.problems) == (0, [], [])
    declared = declared_of(tmp_path / "data" / "public")
    assert declared.splits == {"dev": [SESSIONS[0]]}


def test_a_tier_yaml_built_from_the_queues_carries_the_selection_its_records_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A records file whose tier facts carry the selection builds a tier whose tier.yaml records it as given, and a later input naming no selection keeps it as the file's.

    What would drift silently: the counts chosen and the weights used reaching no file of the
    tier, so tier.yaml says nothing of why a source holds the count it does.
    """

    shares = [
        {
            "pillar": "coding",
            "target": 7,
            "sources": {
                "example-swe": {"weight": 2.0, "chosen": 4},
                "example-cli": {"weight": 1.0, "chosen": 3},
            },
        },
        {
            "pillar": "research",
            "target": 3,
            "sources": {"example-lab": {"weight": 2.0, "chosen": 3}},
            "domains": {
                "ml": {"weight": 1.0, "chosen": {"example-lab": 2}},
                "cs": {"weight": 1.0, "chosen": {"example-lab": 1}},
                "physics": {"weight": 1.0, "chosen": {}},
                "chemistry": {"weight": 1.0, "chosen": {}},
                "biology": {"weight": 1.0, "chosen": {}},
            },
        },
    ]
    selection = {
        "algorithm": "farthest_first",
        "cap": 0.5,
        "shares": shares,
        "queues": "5" * 64,
    }
    records = fresh()
    for record in records:
        record["tier"]["selection"] = selection

    code, _, err, report = build(tmp_path, input_file(tmp_path, records), capsys)

    assert (code, err, report.problems) == (0, [], [])
    root = tmp_path / "data" / "public"
    declared = declared_of(root)
    assert declared.selection is not None
    assert declared.selection.model_dump() == selection
    before = files_of(root)

    code, _, err, report = build(tmp_path, SECOND, capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert declared_of(root).selection == declared.selection
    assert files_of(root)["tier.yaml"] == before["tier.yaml"]
    assert_no_text(report, err)


def test_a_tier_yaml_built_from_sessions_alone_takes_the_selection_from_the_first_input_that_says_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tier built from the records without their trajectories has a tier.yaml with the records' drafting and no selection; the same records with their trajectories and a selection then build onto it.

    tier.yaml takes the splits and the selection from the first input that says them, as the
    sessions-first flow on one root does. What would drift silently: the selection compared
    before the trajectory input, which refused the trajectory phase on the root the sessions
    phase built.
    """

    code, _, err, report = build(
        tmp_path, input_file(tmp_path, sessions_only()), capsys
    )
    assert (code, err, report.problems) == (0, [], [])
    root = tmp_path / "data" / "public"
    before = declared_of(root)
    assert before.selection is None
    assert not (root / "sources" / AGENT / "tasks.parquet").exists()

    selection = {
        "algorithm": "farthest_first",
        "cap": 0.5,
        "shares": [
            {
                "pillar": "coding",
                "target": 2,
                "sources": {"example-swe": {"weight": 2.0, "chosen": 2}},
            }
        ],
        "queues": "6" * 64,
    }
    records = fresh()
    for record in records:
        record["tier"]["selection"] = selection

    code, _, err, report = build(tmp_path, input_file(tmp_path, records), capsys)

    assert (code, err, report.problems) == (0, [], [])
    declared = declared_of(root)
    assert declared.selection is not None
    assert declared.selection.model_dump() == selection
    assert [row.session_sha256 for row in trajectories_of(root, AGENT)] == [SESSIONS[0]]


def test_a_tool_result_under_the_user_role_counts_as_no_user_turn_and_a_rerun_agrees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The survey's kind tells a tool result under the user role from the human's turn, so the row counts one user turn of two user-role messages, and the rerun, which derives the same from the record, holds the session present."""

    records = fresh()
    records[0]["messages"] = [
        PROMPT,
        {
            "role": "user",
            "text": "List the files here.",
            "tool_calls": [],
            "kind": "human",
            "provenance": "recorded",
        },
        {
            "role": "assistant",
            "text": "",
            "tool_calls": [{"name": "ls", "arguments": {"path": "."}}],
            "kind": "assistant",
            "provenance": "recorded",
        },
        {
            "role": "user",
            "text": "Use bullet points for the steps.",
            "tool_calls": [],
            "kind": "tool_result",
            "provenance": "recorded",
        },
        {
            "role": "assistant",
            "text": "a.txt\nb.txt",
            "tool_calls": [],
            "kind": "assistant",
            "provenance": "recorded",
        },
    ]
    records_file = input_file(tmp_path, records)

    code, _, err, _ = build(tmp_path, records_file, capsys)
    root = tmp_path / "data" / "public"
    again_code, _, again_err, again = build(tmp_path, records_file, capsys)

    assert (code, err) == (0, [])
    row = sessions_of(root, AGENT)[0]
    assert (row.turns, row.human_turns, row.own_format_instruction) == (5, 1, False)
    assert (again_code, again_err, again.sources[AGENT].sessions_present) == (0, [], 3)


def test_the_rows_carry_the_counts_the_repository_counter_gives(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the writer counts every record itself, so the rows must carry what the repository's counter gives, and the tests' literals the same, or a pin reads a wrong figure as right."""

    counter = counter_of("o200k_base", 1)
    records = [*RECORDS, SECOND_RECORD]
    build(tmp_path, FIRST, capsys)
    build(tmp_path, SECOND, capsys)
    root = tmp_path / "data" / "public"

    counted = {
        record["source_id"]: sum(
            message_tokens(BuildRecord.model_validate(record).messages, counter)
        )
        for record in records
    }
    written = {
        row.source_id: row.tokens
        for source in (AGENT, CHAT)
        for row in sessions_of(root, source)
    }

    assert counted == COUNTS
    assert written == COUNTS


def test_builds_under_words_count_under_words_and_rerun_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: records under words with counts made under o200k_base landed, their rerun refused and their torn tier past repair.

    The writer counting, the rows carry the words counts, tier.yaml names words, the rerun
    changes no byte, and a torn last move repairs.
    """

    lines = fresh()
    for record in lines:
        record["tier"]["tokenizer"] = "words"
    records = input_file(tmp_path, lines)
    root = tmp_path / "data" / "public"

    code, _, err, report = build(tmp_path, records, capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert {row.source_id: row.tokens for row in sessions_of(root, AGENT)} == {
        "run-0001": 126,
        "run-0002": 110,
        "run-0003": 115,
    }
    assert (root / "tier.yaml").read_bytes() == tier_file_bytes("words")
    before = files_of(root)
    stats = stats_of(root)
    code, _, err, report = build(tmp_path, records, capsys)
    assert (code, err, report.problems) == (0, [], [])
    assert (files_of(root), stats_of(root)) == (before, stats)

    torn = tmp_path / "torn" / "public"
    torn.parent.mkdir()
    failing_move(monkeypatch, len(FIRST_ORDER))
    with pytest.raises(OSError, match="Input/output"):
        write(records, torn)
    monkeypatch.undo()
    assert write(records, torn).problems == []
    assert files_of(torn) == before


def test_a_stored_trajectory_row_is_the_record_s_own_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the row read back, revalidated from its own dumped fields, must equal it, so the stored shape is the record's own."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (stored,) = trajectories_of(root, AGENT)
    rebuilt = TaskRow.model_validate(stored.model_dump())

    assert rebuilt == stored


def test_no_row_of_one_sessions_table_is_alive_while_the_next_table_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: the fold over the sessions tables keeping a table's last row, its messages with it, alive while the next table loads, so a tier's memory is two tables where it is one row's scalar facts.

    Every row and message of each table is weakly referenced as the table is read; at the next
    table's read, and once the tier is read, none is alive, while the tier holds each session's
    facts. The control: the rows of the table just read, alive inside the read.
    """

    root = tmp_path / "public"
    write(FIRST, root)
    reading = tier_module.rows_of
    earlier: list[weakref.ref[SessionRow | Message]] = []
    alive_at_the_next_read: list[int] = []
    alive_inside_the_read: list[int] = []

    def probed[Row: BaseModel](
        at: Path, relative: Relative, table: Table[Row]
    ) -> list[Row]:
        if table is not SESSIONS_TABLE:
            return reading(at, relative, table)

        gc.collect()
        alive_at_the_next_read.append(sum(ref() is not None for ref in earlier))
        rows = reading(at, relative, table)
        read_now = [weakref.ref(row) for row in rows]
        read_now.extend(
            weakref.ref(message) for row in rows for message in row.messages
        )
        earlier.extend(read_now)
        alive_inside_the_read.append(sum(ref() is not None for ref in read_now))

        return rows

    monkeypatch.setattr(tier_module, "rows_of", probed)

    tier = tier_module.read_tier(GivenFolder(Given(str(root)), root))
    gc.collect()

    assert len(alive_at_the_next_read) == 2
    assert alive_at_the_next_read == [0, 0]
    assert alive_inside_the_read == [
        3 + sum(len(row.messages) for row in sessions_of(root, AGENT)),
        1 + sum(len(row.messages) for row in sessions_of(root, CHAT)),
    ]
    assert sum(ref() is not None for ref in earlier) == 0
    assert sorted(held.session_sha256 for held in tier.stored.by_session) == sorted(
        SESSIONS
    )

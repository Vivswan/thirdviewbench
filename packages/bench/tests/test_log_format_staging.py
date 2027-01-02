"""root draft under --log-format staging: a tier root build wrote, read in-process through the store's reader, every session under its stored id with its model as stored, a tier outside the writer's shape refused by position.

The tier is planted from the hand-written records under tests/data/root-build through root
build's own row maker, an agentic source of three sessions and a chat source of one, so the
staged shape the door reads is the writer's and can never drift from it. The adapters' table
is pinned to the contract's worker formats here too.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers.audit import PLANTED
from helpers.endpoint import ENDPOINT_ARGV, GROUP
from helpers.root import rewritten_row
from helpers.root_draft import FORBIDDEN_SCRIPTS, identified, options, records_of
from helpers.store_tier import planted_tier

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.sessions import LOG_FORMATS, WORKER_FORMATS, Turn
from thirdviewbench.contracts.store import SESSIONS_FILE, SessionRow, lean_message
from thirdviewbench.data import store
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.draft.records import RefusedSession
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.staging import (
    FACT_COLUMNS,
    NO_PATTERNS,
    NO_SCRUB_LIST,
    NO_SOURCES,
)
from thirdviewbench.data.store import SESSIONS_TABLE, read_rows, write_rows
from thirdviewbench.readers.adapters import ADAPTERS, NO_STOP_REASONS, Adapter
from thirdviewbench.readers.relay_patterns import read_patterns
from thirdviewbench.workers import GATEWAY, PACKAGE

DATA = PACKAGE / "tests" / "data"
WORKER_DATA = GATEWAY / "tests" / "data"
RECORDS = DATA / "root-build" / "records.jsonl"
GENERIC_TURNS = WORKER_DATA / "sessions" / "generic-turns.jsonl"
PATTERNS = WORKER_DATA / "sessions" / "relay-patterns.json"
STAGING = Reading("staging")

# The two sources of the hand-written records, by folder name, the agentic one first in the tier's listing.
AGENT = "example-agent"
CHAT = "example-chat"

# A source name under the contract that no folder of the tier carries, planted as a row's source.
ELSEWHERE = "planted-elsewhere"


def staged(tmp_path: Path) -> Path:
    """The tier in the store's layout under tmp_path/data, planted from the hand-written records."""

    root = tmp_path / "data" / "staging"
    root.parent.mkdir()
    planted_tier(
        root,
        [
            BuildRecord.model_validate_json(line)
            for line in RECORDS.read_bytes().splitlines()
        ],
    )

    return root


def table_path(root: Path, source: str) -> Path:
    """The source's sessions table."""

    return root / "sources" / source / SESSIONS_FILE


def rows_of(root: Path, source: str) -> list[SessionRow]:
    """The source's rows as stored, in file order."""

    return read_rows(table_path(root, source), SESSIONS_TABLE)


def rewrite_rows(root: Path, source: str, rows: list[SessionRow]) -> None:
    """The source's sessions table as the rows, through the store's writer."""

    write_rows(table_path(root, source), SESSIONS_TABLE, rows)


def kept_ids(err: str) -> list[str]:
    """The session ids the run said kept, in order, as its stderr lines spell them."""

    return re.findall(r"^session (\S+): kept, ", err, re.MULTILINE)


def test_the_draft_reads_every_staged_session_under_its_stored_id_with_the_model_as_stored_and_the_sources_own_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a draft over a staging that hashed the sessions again, filled a model the row does not store, or took the source block from the registry instead of the tier's own files.

    Every kept session is said by its row's id, compared as the stored string; the drafted line's
    model is the row's as stored, None under the chat source; its messages are the row's, in the
    lean form, with their kinds; its source block is the folder's source.yaml and LICENSE.md, the
    writer's own record; and the report names the format.
    """

    root = staged(tmp_path)
    rows = {source: rows_of(root, source) for source in (AGENT, CHAT)}
    expected = {
        record.source_id: record
        for record in (
            BuildRecord.model_validate_json(line)
            for line in RECORDS.read_bytes().splitlines()
        )
    }
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(root,), reading=STAGING))

    stored = [row.session_sha256 for source in (AGENT, CHAT) for row in rows[source]]
    assert kept_ids(capsys.readouterr().err) == stored
    assert (report.sessions, report.unfit, report.refused) == (4, [], [])
    assert report.kept == ["run-0001", "run-0002", "run-0003", "chat-0001"]
    assert report.settings.log_format == "staging"
    written = {record.source_id: record for record in records_of(out)}
    assert list(written) == report.kept
    for held in rows.values():
        for row in held:
            drafted = written[row.source_id]
            assert drafted.session_model == row.session_model
            assert drafted.source == expected[drafted.source_id].source
            assert [lean_message(m) for m in drafted.messages] == row.messages
            assert (drafted.domain, drafted.task_kind, drafted.language) == (
                row.domain,
                row.task_kind,
                row.language,
            )
    assert written["chat-0001"].session_model is None


def test_the_door_reads_the_fact_columns_alone_before_any_row_is_fetched_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What would drift silently: the door opening a source's messages for every row before any session is selected, which the lazy read was built to avoid.

    Every read the store makes for the door is recorded by its column projection: a source's six
    fact columns one at a time over the row group before any of its rows is fetched whole by its
    offset, the agentic source's three rows and the chat source's one fetched after their own
    facts, and no other projection and no whole read of a group; the draft walks the tier twice,
    at the census and at the writing pass, so the sequence comes twice.
    """

    root = staged(tmp_path)
    out = tmp_path / "records.jsonl"
    seen: list[list[str] | None] = []
    records = store.Reader.records

    def spying(
        self: store.Reader, group: int, offset: int | None, columns: list[str] | None
    ) -> object:
        # A projection reads a row group whole; a whole row is fetched by its offset alone.
        assert (columns is None) == (offset is not None)
        seen.append(None if columns is None else list(columns))
        return records(self, group, offset, columns)

    monkeypatch.setattr(store.Reader, "records", spying)

    draft(options(out, paths=(root,), reading=STAGING))

    facts = [[column] for column in FACT_COLUMNS]
    assert FACT_COLUMNS == (
        "source",
        "session_sha256",
        "source_id",
        "raw_session_sha256",
        "session_model",
        "domain",
    )
    walk = [*facts, None, None, None, *facts, None]
    assert seen == [*walk, *walk]


def test_an_agentic_row_storing_no_model_is_refused_by_kind_and_the_chat_source_beside_it_drafts_with_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The model rule: a chat source stores none by contract and its session drafts with None; an agentic source's row storing none, which a hand-edited table alone holds, is refused by the door's kind.

    The refusal names the session's position and never a value, and the sessions beside it are
    drafted.
    """

    root = staged(tmp_path)
    rows = rows_of(root, AGENT)
    rows[1] = rows[1].model_copy(update={"session_model": None})
    rewrite_rows(root, AGENT, rows)
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(root,), reading=STAGING))

    assert report.unfit == [
        RefusedSession(
            source_id=identified("run-0002"),
            source=identified(AGENT),
            reason="the last reply names no model",
        )
    ]
    assert report.kept == ["run-0001", "run-0003", "chat-0001"]
    assert {record.source_id: record.session_model for record in records_of(out)} == {
        "run-0001": "example-model",
        "run-0003": "example-model",
        "chat-0001": None,
    }
    assert "session refused, 1 of 1: the last reply names no model" in (
        capsys.readouterr().err
    )


def not_parquet(root: Path) -> None:
    """The chat source's sessions table replaced by text that is no Parquet file."""

    table_path(root, CHAT).write_text(f"{PLANTED}\n", encoding="utf-8")


def session_outside(root: Path) -> None:
    """The agentic source's second row with the planted word where a session id belongs, written past the contract: refused at the column read, before any row opens."""

    rewritten_row(
        Path("sources") / AGENT / SESSIONS_FILE, SessionRow, 2, session_sha256=PLANTED
    )(root)


def count_outside(root: Path) -> None:
    """The agentic source's second row with a count below zero where its tokens belong, written past the contract: refused when the row is fetched whole, at the census before any call."""

    rewritten_row(Path("sources") / AGENT / SESSIONS_FILE, SessionRow, 2, tokens=-1)(
        root
    )


def source_elsewhere(root: Path) -> None:
    """The agentic source's third row naming another source, a name under the contract, written past the door's rule: a table copied into another source's folder reads so."""

    rewritten_row(
        Path("sources") / AGENT / SESSIONS_FILE, SessionRow, 3, source=ELSEWHERE
    )(root)


def session_twice(root: Path) -> None:
    """The agentic source's table holding its first session again."""

    rows = rows_of(root, AGENT)
    rewrite_rows(root, AGENT, [*rows, rows[0]])


def planted_in_column(column: str, word: str = PLANTED) -> Callable[[Path], bool]:
    """Whether the word sits in the agentic table's column, read back past the contract: the control that a parquet refusal kept the value out of the line."""

    def found(root: Path) -> bool:
        values = pq.read_table(table_path(root, AGENT)).column(column).to_pylist()

        return word in values

    return found


def planted_in_text(root: Path) -> bool:
    """Whether the planted word sits in a file of the tier as written, the control for a refusal of a text file."""

    return any(
        PLANTED.encode("utf-8") in path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    )


def source_outside(root: Path) -> None:
    """The chat source's source.yaml with a pillar outside the contract, the planted word a quoted scalar so the YAML reads and the contract refuses."""

    path = root / "sources" / CHAT / "source.yaml"
    path.write_text(f"pillar: {json.dumps(PLANTED)}\nfamily: chat\n", encoding="utf-8")


def symlink(root: Path) -> None:
    """A symlink under the tier, which a tier never holds."""

    (root / "link").symlink_to(root / "elsewhere")


@pytest.mark.parametrize(
    ("change", "refusal", "planted"),
    [
        (
            not_parquet,
            f"path 1, source 2 of 2, {SESSIONS_FILE}: not a Parquet file the reader takes",
            planted_in_text,
        ),
        (
            session_outside,
            f"path 1, source 1 of 2, {SESSIONS_FILE}: row group 0, offset 1: session_sha256: String should match pattern",
            planted_in_column("session_sha256"),
        ),
        (
            source_elsewhere,
            "path 1, source 1 of 2, row 3: names another source than its folder",
            planted_in_column("source", ELSEWHERE),
        ),
        (
            count_outside,
            f"path 1, source 1 of 2, {SESSIONS_FILE}: row group 0, offset 1: tokens: Input should be greater than or equal to 0",
            None,
        ),
        (
            session_twice,
            "path 1, source 1 of 2, row 4: repeats the session of row 1",
            None,
        ),
        (
            source_outside,
            "path 1, source 2 of 2, source.yaml: union_tag_invalid",
            planted_in_text,
        ),
        (
            symlink,
            "path 1: symlink 1 of 1 under it, which a tier never holds",
            None,
        ),
    ],
    ids=[
        "a sessions table that is no Parquet file",
        "a row whose session id is outside its contract",
        "a row naming another source than its folder",
        "a row whose count is outside its contract",
        "a table holding a session again",
        "a source.yaml outside its contract",
        "a symlink under the tier",
    ],
)
def test_a_tier_outside_the_writers_shape_is_refused_by_position_and_kind_before_any_call_with_no_byte_of_it_said(
    change: Callable[[Path], None],
    refusal: str,
    planted: Callable[[Path], bool] | None,
    tmp_path: Path,
) -> None:
    """A staging the writer would not have written is refused whole at the first pass, before any call, by the path's place, the source's position, the store's position or the row's and the problem's kind.

    The planted word, in the tier under every change that writes one, reaches no refusal: the
    control reads it back from where the change put it.
    """

    root = staged(tmp_path)
    change(root)
    out = tmp_path / "records.jsonl"

    with pytest.raises(ValueError) as refused:
        draft(options(out, paths=(root,), reading=STAGING, scripts=FORBIDDEN_SCRIPTS))

    assert str(refused.value).startswith(refusal)
    assert PLANTED not in str(refused.value)
    assert ELSEWHERE not in str(refused.value)
    assert planted is None or planted(root)


def test_a_patterns_file_is_refused_under_staging_whose_turns_were_kept_when_the_tier_was_built(
    tmp_path: Path,
) -> None:
    """The sessions worker reads nothing under staging, so a patterns file would be recorded on the report and applied nowhere: the run refuses it by the flag before any read."""

    root = staged(tmp_path)
    out = tmp_path / "records.jsonl"
    reading = Reading("staging", read_patterns(PATTERNS))

    with pytest.raises(ValueError, match=re.escape(NO_PATTERNS)):
        draft(options(out, paths=(root,), reading=reading, scripts=FORBIDDEN_SCRIPTS))


def test_root_draft_takes_staging_at_the_command_line_as_a_format_of_its_own(
    tmp_path: Path,
) -> None:
    """The flag's choices come from the contract's LOG_FORMATS, so root draft, which reads every format, takes staging where the audit, which reads through the worker alone, lists the worker's three."""

    args = build_parser().parse_args(
        [
            "root",
            "draft",
            "tier",
            "--out",
            str(tmp_path / "records.jsonl"),
            "--score",
            "0.5",
            "--similarity",
            "0.9",
            "--drafters",
            f"{GROUP}:d",
            "--scorers",
            f"{GROUP}:s",
            f"{GROUP}:s2",
            "--embedder",
            f"{GROUP}:e",
            *ENDPOINT_ARGV,
            "--log-format",
            "staging",
        ]
    )

    assert args.log_format == "staging"


def test_the_staging_row_names_no_worker_and_the_worker_rows_are_the_contracts_worker_formats() -> (
    None
):
    """The adapters' table and the contract agree on which formats the sessions worker reads: the worker's own typed table holds three, and staging is read in-process.

    A row added tomorrow declares which, and this pin holds the two declarations together.
    """

    assert (
        tuple(ADAPTERS) == LOG_FORMATS == ("claude-code", "generic", "codex", "staging")
    )
    assert (
        tuple(name for name, row in ADAPTERS.items() if row.worker)
        == WORKER_FORMATS
        == ("claude-code", "generic", "codex")
    )
    assert ADAPTERS["staging"] == Adapter(
        keys_by_content=False,
        subagents_apart=False,
        harness_relays=False,
        stop_reasons=NO_STOP_REASONS,
        worker=False,
    )
    assert (STAGING.keys_by_content, STAGING.subagents_apart) == (False, False)


def test_a_worker_record_never_carries_the_staging_format() -> None:
    """A turn, a tail or a reading line names a worker's format: staging is no value a worker writes, and the contract refuses it on the record where it would otherwise read as one."""

    turn = json.loads(GENERIC_TURNS.read_bytes().splitlines()[0])

    with pytest.raises(RefusalError, match="log_format"):
        Turn.model_validate({**turn, "log_format": "staging"})
    assert Turn.model_validate(turn).log_format == "generic"


def test_a_scrub_list_is_refused_under_staging_whose_stored_id_covers_the_text(
    tmp_path: Path,
) -> None:
    """A scrub list under staging would change text the row's id covers, or be recorded and applied nowhere: the run refuses it by the flag before any read, as it refuses a patterns file."""

    root = staged(tmp_path)
    out = tmp_path / "records.jsonl"
    scrub = tmp_path / "scrub.json"
    scrub.write_text("secret\tredacted\n", encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(NO_SCRUB_LIST)):
        draft(
            options(
                out,
                paths=(root,),
                reading=STAGING,
                scrub_list=scrub,
                scripts=FORBIDDEN_SCRIPTS,
            )
        )


def test_a_folder_inside_a_tier_given_as_the_root_is_refused_where_the_tier_root_selects_every_session(
    tmp_path: Path,
) -> None:
    """The writer's sources folder, or any folder with no source folder under sources/, given as the root once ran as an empty success: it is refused as no tier root, by the path's place and the kind, where the tier root itself selects all four."""

    root = staged(tmp_path)
    out = tmp_path / "records.jsonl"

    with pytest.raises(ValueError) as refused:
        draft(
            options(
                out,
                paths=(root / "sources",),
                reading=STAGING,
                scripts=FORBIDDEN_SCRIPTS,
            )
        )
    whole = draft(options(out, paths=(root,), reading=STAGING))

    assert str(refused.value) == f"path 1: {NO_SOURCES}"
    assert (whole.sessions, len(whole.selected), len(whole.kept)) == (4, 4, 4)


def test_two_sources_publishing_one_source_id_are_two_sessions_both_drafted_and_both_held_done_on_a_rerun(
    tmp_path: Path,
) -> None:
    """The census once keyed a session by its source id alone, so two staged sources sharing one lost a valid session in silence, four stored and three read back.

    Keyed by source and source id, both are selected and kept, and a rerun holds both done
    and drafts nothing again.
    """

    records = [
        BuildRecord.model_validate_json(line)
        for line in RECORDS.read_bytes().splitlines()
    ]
    records[3] = records[3].model_copy(update={"source_id": "run-0001"})
    root = tmp_path / "data" / "staging"
    root.parent.mkdir()
    planted_tier(root, records)
    out = tmp_path / "records.jsonl"

    first = draft(options(out, paths=(root,), reading=STAGING))
    again = draft(options(out, paths=(root,), reading=STAGING))

    assert (first.sessions, first.selected) == (
        4,
        ["run-0001", "run-0002", "run-0003", "run-0001"],
    )
    assert first.kept == ["run-0001", "run-0002", "run-0003", "run-0001"]
    assert [(r.source.name, r.source_id) for r in records_of(out)] == [
        (AGENT, "run-0001"),
        (AGENT, "run-0002"),
        (AGENT, "run-0003"),
        (CHAT, "run-0001"),
    ]
    assert (again.sessions, again.done, again.selected, again.kept) == (4, 4, [], [])


def other_staged(tmp_path: Path) -> Path:
    """A second tier the writer writes under its own data folder from the same records with run-0001's closing reply changed, so its first session is another session under the same source and source id.

    Under the first tier's data folder the writer would refuse the three sessions that tier
    already holds.
    """

    records = [
        BuildRecord.model_validate_json(line)
        for line in RECORDS.read_bytes().splitlines()
    ]
    closing = records[0].messages[-1].model_copy(update={"text": "guide.md"})
    records[0] = records[0].model_copy(
        update={"messages": [*records[0].messages[:-1], closing]}
    )
    root = tmp_path / "second" / "other"
    root.parent.mkdir()
    planted_tier(root, records)

    return root


def test_two_roots_holding_one_source_id_under_one_source_are_refused_by_both_positions_in_either_order(
    tmp_path: Path,
) -> None:
    """Two roots each with a valid row under one source and source id, with different sessions, once both read and left the census's growing-log rule to pick one, so reversing the roots changed the session selected.

    One row per (source, source id) across every root given, the staging reader's own rule:
    the repeat is refused by both rows' positions, whichever root comes first, where each root
    alone drafts its four.
    """

    first = staged(tmp_path)
    second = other_staged(tmp_path)
    out = tmp_path / "records.jsonl"
    repeat = (
        "path 2, source 1 of 2, row 1: names the source id of "
        "path 1, source 1 of 2, row 1"
    )

    with pytest.raises(ValueError) as forward:
        draft(
            options(
                out, paths=(first, second), reading=STAGING, scripts=FORBIDDEN_SCRIPTS
            )
        )
    with pytest.raises(ValueError) as reversed_roots:
        draft(
            options(
                out, paths=(second, first), reading=STAGING, scripts=FORBIDDEN_SCRIPTS
            )
        )
    alone = draft(options(tmp_path / "alone.jsonl", paths=(second,), reading=STAGING))

    assert str(forward.value) == repeat
    assert str(reversed_roots.value) == repeat
    assert (alone.sessions, len(alone.kept)) == (4, 4)
    assert (
        rows_of(second, AGENT)[0].session_sha256
        != rows_of(first, AGENT)[0].session_sha256
    )

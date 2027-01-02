"""thirdviewbench root build over hand-written records, what it refuses: each refusal names the line, leaves the folder as it was and leaks nothing of the record into the problem.

Among them a disagreement with the built tier, a malformed line, a symlink under the folder, a
stored table the reader refuses, tier.yaml against the records' tokenizer and the flags, and a
report path that would harm; and the dry run over several files, which names every refusal of
every file against the tier as the files before it would leave it, the chain of real landings its
oracle, and writes nothing. The tier it writes is test_root_build_tier.py's.
"""

import copy
import errno
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers.root_build import (
    AGENT,
    CHAT,
    FIRST,
    OTHER_MESSAGES,
    OTHER_TIER_FILE,
    PICK,
    RECORDS,
    SECOND,
    SECOND_RECORD,
    SENTINEL,
    SESSIONS,
    TEXTS,
    assert_no_text,
    build,
    files_of,
    fresh,
    input_file,
    named,
    plant,
    plant_sessions,
    plant_tier_file,
    plant_trajectories,
    row_for,
    run,
    sessions_of,
    stats_of,
    tier_file_bytes,
    trajectories_of,
    written_files,
)

from thirdviewbench import cli
from thirdviewbench.contracts.build import (
    MIN_SESSION_TOKENS,
    BuildReport,
    Problem,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.store import (
    Author,
    Fact,
    Query,
    SessionRow,
    TaskRow,
    TierFile,
)

# A source's files as a case plants them under a folder, the agentic source's own document.
AGENT_SOURCE_YAML = b"pillar: coding\nfamily: cli\nsource_url: https://example.com/sessions\nlicense: CC-BY-4.0\ntier: public\n"


# The second record's session as a row under another source, the same content and so the same id.
def row_under(source: str, record: dict[str, Any] = RECORDS[1]) -> SessionRow:
    """The record's row as the source named would hold it: the same messages, so the same id, under the other name."""

    return row_for({**record, "source": {**record["source"], "name": source}})


def trajectory_under(source: str, session: str) -> TaskRow:
    """A hand-written trajectory row under the source, its own session given."""

    human = Author(kind="human", model=None)

    return TaskRow(
        source=source,
        session_sha256=session,
        queries=[
            Query(
                prompt="Which shape?",
                kind="normal",
                author=human,
                facts=[Fact(text="Names it.", author=human)],
            )
        ],
    )


# Delete the key at an edit's path.
DROP = object()


@dataclass(frozen=True)
class Refusal:
    """One refusal: the first input changed by edits (line index, dotted path, value or DROP) and appended lines, files planted under the data folder, tables planted under a tier by (tier, source) with their rows, and the problems the run names.

    Each problem as (line, source, source id, name).
    """

    expected: list[tuple[int, str | None, str | None, str]]
    edits: tuple[tuple[int, str, object], ...] = ()
    appended: tuple[object, ...] = ()
    planted: dict[str, bytes] = field(default_factory=dict)
    tables: dict[tuple[str, str], list[SessionRow]] = field(default_factory=dict)


# Every refusal by name, one per rule, each leaving the folder untouched.
REFUSALS: dict[str, Refusal] = {
    "key given twice in the input": Refusal(
        appended=(RECORDS[1],), expected=[(5, AGENT, "run-0002", "key_repeated")]
    ),
    "source facts differ between lines": Refusal(
        edits=((2, "source.license", "MIT"),),
        expected=[(3, AGENT, "run-0003", "source_disagrees")],
    ),
    "tier facts differ between lines": Refusal(
        edits=((3, "tier.seed", 8),),
        expected=[(4, CHAT, "chat-0001", "tier_disagrees")],
    ),
    "source.yaml under the folder says otherwise": Refusal(
        planted={
            f"public/sources/{AGENT}/source.yaml": b"pillar: coding\nfamily: swe\nsource_url: https://example.com/sessions\nlicense: CC-BY-4.0\ntier: public\n"
        },
        expected=[(1, AGENT, "run-0001", "source_disagrees")],
    ),
    "LICENSE.md under the folder says otherwise": Refusal(
        planted={
            f"public/sources/{AGENT}/LICENSE.md": b"# Other\n",
            f"public/sources/{AGENT}/source.yaml": AGENT_SOURCE_YAML,
        },
        expected=[(1, AGENT, "run-0001", "source_disagrees")],
    ),
    "a source folder with files and no source.yaml": Refusal(
        planted={f"public/sources/{AGENT}/LICENSE.md": b"# Other\n"},
        expected=[(1, AGENT, "run-0001", "source_missing")],
    ),
    "tier.yaml under the folder says otherwise": Refusal(
        planted={"public/tier.yaml": OTHER_TIER_FILE},
        expected=[(1, AGENT, "run-0001", "tier_disagrees")],
    ),
    "tier.yaml counts under another tokenizer than the records' tier facts": Refusal(
        planted={"public/tier.yaml": tier_file_bytes("words")},
        expected=[
            (1, AGENT, "run-0001", "tier_disagrees"),
            (1, AGENT, "run-0001", "tokenizer_disagrees"),
        ],
    ),
    "the session's id is under another source of the folder": Refusal(
        planted={"public/tier.yaml": tier_file_bytes()},
        tables={("public", "other"): [row_under("other")]},
        expected=[(2, AGENT, "run-0002", "session_elsewhere")],
    ),
    "the session's id is in a tier beside the folder": Refusal(
        tables={("personal", "other"): [row_under("other")]},
        expected=[(2, AGENT, "run-0002", "session_elsewhere")],
    ),
    "the same content under two sources of the input": Refusal(
        appended=(
            {
                **RECORDS[3],
                "source_id": "chat-0002",
                "messages": RECORDS[1]["messages"],
            },
        ),
        expected=[(5, CHAT, "chat-0002", "session_elsewhere")],
    ),
    "the same session and queries under two sources of the input": Refusal(
        appended=(
            {
                **RECORDS[3],
                "source_id": "chat-0002",
                "messages": RECORDS[0]["messages"],
                "trajectory": RECORDS[0]["trajectory"],
            },
        ),
        expected=[(5, CHAT, "chat-0002", "session_elsewhere")],
    ),
    "the same content under two keys with another session model": Refusal(
        appended=(
            {**RECORDS[1], "source_id": "run-0005", "session_model": "other-model"},
        ),
        expected=[(5, AGENT, "run-0005", "index_disagrees")],
    ),
    "a model-drafted query without its scores": Refusal(
        edits=((0, "trajectory.queries.1.author.scores", DROP),),
        expected=[(1, AGENT, "run-0001", "not_a_record")],
    ),
    "a human query carrying scores": Refusal(
        edits=((0, "trajectory.queries.0.author.scores", {"decider-model": 0.5}),),
        expected=[(1, AGENT, "run-0001", "not_a_record")],
    ),
    "an agentic session without its session model": Refusal(
        edits=((0, "session_model", DROP),),
        expected=[(1, AGENT, "run-0001", "not_a_record")],
    ),
    "a chat session with a session model": Refusal(
        edits=((3, "session_model", "example-model"),),
        expected=[(4, CHAT, "chat-0001", "not_a_record")],
    ),
    "a coding session carrying a domain": Refusal(
        edits=((0, "domain", "physics"),),
        expected=[(1, AGENT, "run-0001", "not_a_record")],
    ),
    "a chat session carrying a domain": Refusal(
        edits=((3, "domain", "physics"),),
        expected=[(4, CHAT, "chat-0001", "not_a_record")],
    ),
    "a line that is no JSON": Refusal(
        appended=("{",), expected=[(5, None, None, "not_a_record")]
    ),
    "a record carrying its own token count": Refusal(
        edits=((3, "tokens", 15),),
        expected=[(4, CHAT, "chat-0001", "not_a_record")],
    ),
}


OTHER_PICK = {**PICK, "raw_session_sha256": "b" * 64}


# Refusals read against a tier the first input built: the input lines, and the problems named.
BUILT_REFUSALS: dict[str, tuple[list[object], list[tuple[int, str, str, str]]]] = {
    "the key held by the stored row as another session": (
        [{**RECORDS[1], "messages": OTHER_MESSAGES}],
        [(1, AGENT, "run-0002", "key_taken")],
    ),
    "the session held by the stored row with another session model": (
        [
            {**RECORDS[1], "session_model": "other-model"},
            {**SECOND_RECORD, "session_model": "other-model"},
        ],
        [(1, AGENT, "run-0002", "index_disagrees")],
    ),
    "the session held by the stored row under a new key with another session model": (
        [
            {**RECORDS[1], "source_id": "other-key", "session_model": "other-model"},
            {**SECOND_RECORD, "session_model": "other-model"},
        ],
        [(1, AGENT, "other-key", "index_disagrees")],
    ),
    "the session held by the stored row as built from no pick, the record picked": (
        [{**RECORDS[1], "picked": PICK}],
        [(1, AGENT, "run-0002", "index_disagrees")],
    ),
}


LEAKS: dict[str, tuple[tuple[int, str, object], ...]] = {
    "an extra key on a message": (
        (3, "messages.0", {"role": "user", "text": "x", SENTINEL: 1, "tool_calls": []}),
    ),
    "an unknown source pillar": ((3, "source.pillar", SENTINEL),),
    "an unknown author kind": ((0, "trajectory.queries.0.author", {"kind": SENTINEL}),),
    "a message of an unknown role": (
        (3, "messages.0", {"role": SENTINEL, "text": SENTINEL, "tool_calls": []}),
    ),
    "a source name outside the rule": ((3, "source.name", SENTINEL.title()),),
}


def edited(document: Any, path: str, value: object) -> None:  # noqa: ANN401
    """Set, or under DROP delete, the key the dotted path names, a number naming a list's item."""

    *parents, last = path.split(".")
    for part in parents:
        document = document[int(part)] if isinstance(document, list) else document[part]

    key: str | int = last
    if isinstance(document, list):
        key = int(last)

    if value is DROP:
        del document[key]
        return

    document[key] = value


@pytest.mark.parametrize("linked", [f"sources/{AGENT}/LICENSE.md", f"sources/{AGENT}"])
def test_a_symlink_under_the_folder_is_refused_before_any_write(
    linked: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the walker lists a symlink and never follows it, so a write through one would land outside the tier and report success; a link at a file or a folder ends the run with nothing written anywhere."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = elsewhere / "target"
    link = root / linked
    if link.is_dir():
        link.rename(target)
    else:
        target.write_bytes(link.read_bytes())
        link.unlink()

    link.symlink_to(target)
    outside_before = files_of(elsewhere)
    before = files_of(root)

    code, out, err = run(["build", str(root), "--from", str(SECOND)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [f"root build: {linked}: a symlink, which a tier never holds"],
    )
    assert files_of(root) == before
    assert files_of(elsewhere) == outside_before


@pytest.mark.parametrize("name", list(BUILT_REFUSALS))
def test_a_record_disagreeing_with_the_built_tier_is_refused(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: for a key or session the tier holds, stored rows and files decide, so another session model, token count, session or trajectory content under them is named and nothing written, where root check would reject the tier."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    lines, expected = BUILT_REFUSALS[name]

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, out) == (1, [])
    assert named(report) == expected
    assert files_of(root) == before
    assert_no_text(report, err)


def test_a_session_rebuilt_under_another_pick_is_a_disagreement_not_already_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two runs that truncate to one stored session once kept the first run's identity on a rebuild, "already present".

    The picked run is an identity field of the row, so the same session under another pick is
    refused by the field's name, and under the same pick it is present as before.
    """

    code, _, _, _ = build(
        tmp_path, input_file(tmp_path, [{**RECORDS[1], "picked": PICK}]), capsys
    )
    root = tmp_path / "data" / "public"
    (row,) = sessions_of(root, AGENT)

    assert (code, row.raw_session_sha256) == (0, "a" * 64)

    again, _, _, same = build(
        tmp_path, input_file(tmp_path, [{**RECORDS[1], "picked": PICK}]), capsys
    )
    other, _, err, refused = build(
        tmp_path, input_file(tmp_path, [{**RECORDS[1], "picked": OTHER_PICK}]), capsys
    )

    assert (again, named(same)) == (0, [])
    assert (other, named(refused)) == (1, [(1, AGENT, "run-0002", "index_disagrees")])
    assert "a" * 64 not in "\n".join(err) and "b" * 64 not in "\n".join(err)
    assert_no_text(refused, err)


def test_a_source_folder_without_its_source_yaml_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: root check names the missing source.yaml, and the writer refuses to add to the source without its original document rather than writing the record's copy back in its place."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (root / "sources" / AGENT / "source.yaml").unlink()
    before = files_of(root)

    code, _, _, report = build(tmp_path, SECOND, capsys)

    assert code == 1
    assert named(report) == [(1, AGENT, "run-0004", "source_missing")]
    assert files_of(root) == before


def test_a_session_under_the_folder_and_in_a_tier_beside_it_is_named_with_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a session already stored here that a sibling tier's sessions table holds too is an overlap root check rejects, so a rerun names both places rather than passing on the local copy alone."""

    build(tmp_path, FIRST, capsys)
    plant_sessions(tmp_path / "data" / "personal", "other", [row_under("other")])
    before = files_of(tmp_path / "data")

    code, _, _, report = build(tmp_path, FIRST, capsys)

    assert code == 1
    assert named(report) == [(2, AGENT, "run-0002", "session_elsewhere")]
    assert (
        report.problems[0].detail
        == "its session is under the folder and in the tier personal"
    )
    assert files_of(tmp_path / "data") == before


def test_a_malformed_line_leaves_the_folder_untouched_and_a_valid_input_then_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: whole or nothing, with the control: the same folder, a valid input, the files appear."""

    lines = fresh()
    lines[3]["messages"] = []
    root = tmp_path / "data" / "public"

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, out) == (1, [])
    assert err == [
        "line 4: not_a_record: messages: List should have at least 1 item after validation, not 0",
        f"1 problem(s), nothing written under {root}",
    ]
    assert named(report) == [(4, CHAT, "chat-0001", "not_a_record")]
    assert (report.hashes, report.tier_file) == ({}, None)
    assert {
        source: counts.sessions_refused for source, counts in report.sources.items()
    } == {AGENT: 0, CHAT: 1}
    assert not root.exists()

    code, _, err, report = build(tmp_path, FIRST, capsys)
    assert (code, err, report.problems) == (0, [], [])
    assert set(files_of(root)) == written_files((AGENT, CHAT), with_tasks=(AGENT,))


def test_an_empty_input_writes_nothing_and_exits_0_where_a_broken_line_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: zero records is a clean run that makes no folder, told from a line that is no record by the exit code alone."""

    root = tmp_path / "data" / "public"

    code, out, err, report = build(tmp_path, input_file(tmp_path, []), capsys)

    assert (code, out, err) == (0, ["0 record(s), nothing written"], [])
    assert (report.sources, report.hashes, report.problems, report.tier_file) == (
        {},
        {},
        [],
        None,
    )
    assert not root.exists()

    code, _, err, report = build(tmp_path, input_file(tmp_path, ["{"]), capsys)
    assert code == 1
    assert named(report) == [(1, None, None, "not_a_record")]
    assert err[0] == "line 1: not_a_record: json_invalid"
    assert not root.exists()


@pytest.mark.parametrize("name", list(REFUSALS))
def test_a_refusal_names_the_line_and_leaves_the_folder_as_it_was(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: each rule root check holds a tier to, refused by the writer before a byte lands, named by line and kind, with no session text in the problem or on stderr."""

    case = REFUSALS[name]
    lines: list[object] = list(fresh())
    for index, path, value in case.edits:
        edited(lines[index], path, value)

    lines.extend(case.appended)
    data = tmp_path / "data"
    plant(data, case.planted)
    for (tier, source), rows in case.tables.items():
        plant_sessions(data / tier, source, rows)
    before = files_of(data)

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, out) == (1, [])
    assert named(report) == case.expected
    assert (
        err[-1]
        == f"{len(case.expected)} problem(s), nothing written under {data / 'public'}"
    )
    assert files_of(data) == before
    assert (report.hashes, report.tier_file) == ({}, None)
    assert_no_text(report, err)


def test_flags_declaring_another_truncation_than_tier_yaml_are_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a later build under other flags cutting sessions another way into a tier whose tier.yaml declares the first; the build names tier.yaml and the records' own facts, each by kind, and writes nothing."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    report_file = tmp_path / "report.json"

    code, out, err = run(
        [
            "build",
            str(root),
            "--from",
            str(SECOND),
            "--report",
            str(report_file),
            "--tool-output-threshold",
            "30000",
            "--tool-output-head",
            "10000",
            "--tool-output-tail",
            "10000",
        ],
        capsys,
    )

    assert (code, out) == (1, [])
    report = BuildReport.model_validate_json(report_file.read_bytes())
    assert [(problem.name, problem.detail) for problem in report.problems] == [
        (
            "truncation_disagrees",
            "tier.yaml declares another tool-output truncation than this build's",
        ),
        (
            "truncation_disagrees",
            "the records' tier facts declare another tool-output truncation than this build's",
        ),
    ]
    assert err[-1] == f"2 problem(s), nothing written under {root}"
    assert files_of(root) == before


def test_records_naming_another_tokenizer_than_tier_yaml_are_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: records under another tokenizer than tier.yaml's count sessions another way than the tier counted them, a wrong count no check reads.

    The build names tier.yaml by kind, and the control, the same input under the tier's
    tokenizer, lands whole.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    second = {**SECOND_RECORD, "tier": {**SECOND_RECORD["tier"], "tokenizer": "words"}}

    code, _, err, report = build(tmp_path, input_file(tmp_path, [second]), capsys)

    assert code == 1
    assert [(problem.name, problem.detail) for problem in report.problems] == [
        (
            "tier_disagrees",
            "tier.yaml says otherwise than the records' tier facts under the folder",
        ),
        (
            "tokenizer_disagrees",
            "tier.yaml counts tokens under another tokenizer than the records' tier facts name",
        ),
    ]
    assert files_of(root) == before
    assert_no_text(report, err)

    same = {**second, "tier": {**second["tier"], "tokenizer": "o200k_base"}}
    code, _, err, report = build(tmp_path, input_file(tmp_path, [same]), capsys)

    assert (code, err, report.problems) == (0, [], [])
    declared = TierFile.model_validate(
        yaml.safe_load((root / "tier.yaml").read_bytes())
    )
    assert declared.tokenizer == "o200k_base"
    assert len(trajectories_of(root, AGENT)) == 2


@pytest.mark.parametrize(
    ("planted", "said"),
    [
        (
            "garbage",
            f"sources/{AGENT}/sessions.parquet: not a Parquet file the reader takes: run root check",
        ),
        (
            "one session twice",
            f"sources/{AGENT}/sessions.parquet row 2: names the session of sources/{AGENT}/sessions.parquet row 1: run root check",
        ),
        (
            "one source id twice",
            f"sources/{AGENT}/sessions.parquet row 2: names the source id of sources/{AGENT}/sessions.parquet row 1: run root check",
        ),
        (
            "one picked run twice",
            f"sources/{AGENT}/sessions.parquet row 2: names the raw session hash of sources/{AGENT}/sessions.parquet row 1: run root check",
        ),
        (
            "a row under another source's folder",
            "sources/other/sessions.parquet row 1: names another source than its folder: run root check",
        ),
        (
            "no tier.yaml over the stored sessions",
            "sessions are stored under no tier.yaml: restore it or rebuild the tier",
        ),
    ],
)
def test_a_sessions_table_root_check_would_refuse_is_refused_before_any_write(
    planted: str, said: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a build onto a tier root check would fail compounds it.

    A table the reader refuses, a session, a source id or a picked run a table names twice, a
    row under another source's folder, or sessions under no tier.yaml stops the run with that
    line on stderr, no row's value in it, and nothing written.
    """

    data = tmp_path / "data"
    root = data / "public"
    plant_tier_file(root)
    second = row_for(RECORDS[1])
    third = row_for(RECORDS[2])
    if planted == "garbage":
        plant(data, {f"public/sources/{AGENT}/sessions.parquet": b"not parquet\n"})
    elif planted == "one session twice":
        plant_sessions(root, AGENT, [second, second])
    elif planted == "one source id twice":
        plant_sessions(
            root, AGENT, [second, third.model_copy(update={"source_id": "run-0002"})]
        )
    elif planted == "one picked run twice":
        plant_sessions(
            root,
            AGENT,
            [
                second.model_copy(update={"raw_session_sha256": "a" * 64}),
                third.model_copy(update={"raw_session_sha256": "a" * 64}),
            ],
        )
    elif planted == "a row under another source's folder":
        plant_sessions(root, "other", [second])
    else:
        plant_sessions(root, AGENT, [second])
        (root / "tier.yaml").unlink()
    before = files_of(data)

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (1, [], [f"root build: {said}"])
    assert "run-0002" not in err[0] and "a" * 64 not in err[0]
    assert files_of(data) == before


@pytest.mark.parametrize("name", list(LEAKS))
def test_a_refused_record_leaks_nothing_of_itself_into_the_problem(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: pydantic's location carries an extra key the input gave and its words echo a wrong discriminator tag, so the detail is the location's path and the error's type, and the planted text appears nowhere."""

    lines: list[object] = list(fresh())
    for index, path, value in LEAKS[name]:
        edited(lines[index], path, value)

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, out) == (1, [])
    assert [problem.name for problem in report.problems] == ["not_a_record"]
    assert SENTINEL not in report.model_dump_json().lower()
    assert all(SENTINEL not in line.lower() for line in err)


@pytest.mark.parametrize("what", ["session", "trajectory"])
def test_a_session_under_two_sources_or_a_trajectory_stored_twice_is_refused_by_place(
    what: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a session under two sources' tables, or with two trajectory rows in its table, is a tier root check rejects, and a reader keyed by id would let the later row stand for it.

    The refusal names both rows' places and no id. A trajectory row under a second source is
    that source's orphan, refused by the row alone (the next case), since the session's row
    sits under one source or is refused first.
    """

    data = tmp_path / "data"
    root = data / "public"
    plant_tier_file(root)
    if what == "session":
        plant_sessions(root, "a", [row_under("a")])
        plant_sessions(root, "b", [row_under("b")])
        said = "sources/b/sessions.parquet row 1: names the session of sources/a/sessions.parquet row 1: run root check"
    else:
        plant_sessions(root, "a", [row_under("a")])
        trajectory = trajectory_under("a", SESSIONS[1])
        plant_trajectories(root, "a", [trajectory, trajectory])
        said = "sources/a/tasks.parquet row 2: names the trajectory of sources/a/tasks.parquet row 1: run root check"
    before = files_of(data)

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (1, [], [f"root build: {said}"])
    assert SESSIONS[1] not in err[0] and "t-0001" not in err[0]
    assert files_of(data) == before


@pytest.mark.parametrize("held", ["no sessions table", "a sessions table without it"])
def test_a_trajectory_row_of_a_session_its_source_lacks_refuses_the_tier_before_any_write(
    held: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a tasks table row whose session its source's sessions table lacks, as a sessions table removed by hand leaves it, let an input bring that session under another source and rewrote the row with the other source's name.

    Root check then refused the tier. Now the tier is refused at the read, by the row's place
    and kind, and nothing is written. The other way round, a tasks table missing a stored
    session's row, is what the input restores (test_root_build_tier's restoration case).
    """

    data = tmp_path / "data"
    root = data / "public"
    plant_tier_file(root)
    if held == "a sessions table without it":
        plant_sessions(root, "a", [row_under("a", RECORDS[3])])
    plant_trajectories(root, "a", [trajectory_under("a", SESSIONS[1])])
    before = files_of(data)

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [
            "root build: sources/a/tasks.parquet row 1: names a session its source lacks: run root check"
        ],
    )
    assert all(session not in err[0] for session in SESSIONS)
    assert files_of(data) == before


@pytest.mark.parametrize(
    ("report", "said"),
    [
        ("data/public/report.json", "sits under the tier"),
        ("data", "is above the tier"),
        ("input/records.jsonl", "is the input"),
        ("input", "is a folder"),
    ],
)
def test_a_report_path_that_would_harm_is_refused_before_the_run(
    report: str, said: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a report under the tier fails its layout, one above it is where the build makes a folder, one at the input overwrites the records, one at a folder fails after the build, so each is a usage error before anything runs."""

    records = input_file(tmp_path, fresh())
    root = tmp_path / "data" / "public"

    code, out, err = run(
        [
            "build",
            str(root),
            "--from",
            str(records),
            "--report",
            str(tmp_path / report),
        ],
        capsys,
    )

    assert (code, out) == (2, [])
    assert f"--report: {tmp_path / report} {said}" in err[-1]
    assert not root.exists()
    assert records.read_bytes() == FIRST.read_bytes()


def test_a_report_that_cannot_be_written_is_exit_1_with_the_tier_as_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a report path whose parent is a file fails only after the build, and that failure is the run's own exit 1 and not an escaped error."""

    records = input_file(tmp_path, fresh())
    root = tmp_path / "data" / "public"
    root.parent.mkdir()

    code, out, err = run(
        [
            "build",
            str(root),
            "--from",
            str(records),
            "--report",
            str(records / "report.json"),
        ],
        capsys,
    )

    assert (code, out) == (1, [])
    assert err[0].startswith("root build: --report: ")
    assert set(files_of(root)) == written_files((AGENT, CHAT), with_tasks=(AGENT,))


def test_a_folder_where_a_table_would_go_is_refused_before_any_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a folder at a table's destination would fail the move after the other files landed, so it is named before the first write and the tier stays as it was."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (root / "sources" / AGENT / "tasks.parquet").unlink()
    (root / "sources" / AGENT / "tasks.parquet").mkdir()
    before = files_of(root)

    code, out, err = run(["build", str(root), "--from", str(SECOND)], capsys)

    assert (code, out, err) == (
        1,
        [],
        ["root build: tasks table 1 of 1 of the plan: its place is there and no file"],
    )
    assert files_of(root) == before


def test_a_file_on_the_way_to_a_source_file_is_refused_before_any_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a file where a source's folder should be would fail the staging after the other source's files were staged, so it is named before the first write."""

    data = tmp_path / "data"
    plant(data, {f"public/sources/{CHAT}": b"not a folder\n"})
    before = files_of(data)

    code, out, err = run(["build", str(data / "public"), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [
            "root build: source file 3 of 4 of the plan: a folder on the way to it is there and no folder"
        ],
    )
    assert files_of(data) == before


def test_a_problem_line_below_one_or_not_an_integer_is_refused() -> None:
    """What would drift silently: a problem's line is the editor's, from 1, and the contract refuses 0 and a numeric string, which a plain count would let through."""

    fields: dict[str, object] = {
        "source": None,
        "source_id": None,
        "name": "not_a_record",
        "detail": "x",
    }

    with pytest.raises(RefusalError):
        Problem.model_validate({"line": 0, **fields})

    with pytest.raises(RefusalError):
        Problem.model_validate({"line": "1", **fields})

    assert Problem.model_validate({"line": 1, **fields}).line == 1


@pytest.mark.parametrize("key", ["run-0002", "other-key"])
@pytest.mark.parametrize(
    ("name", "value", "given"),
    [("tokens", 99, "the record's 127")],
)
def test_a_stored_row_whose_counts_disagree_with_the_record_is_refused(
    name: str,
    value: int,
    given: str,
    key: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: the tokens a row carries come from the messages under the tier's tokenizer, which the row's contract cannot redo, so a stored row saying otherwise cannot take the session back under its own key or a new one.

    The count the writer measured is said with the record's figure.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    plant_sessions(
        root,
        AGENT,
        [
            row.model_copy(update={name: value}) if row.source_id == "run-0002" else row
            for row in sessions_of(root, AGENT)
        ],
    )
    before = files_of(root)

    code, _, err, report = build(
        tmp_path, input_file(tmp_path, [{**RECORDS[1], "source_id": key}]), capsys
    )

    assert code == 1
    assert named(report) == [(1, AGENT, key, "index_disagrees")]
    assert (
        report.problems[0].detail
        == f"the stored row holds this session with another {name} than {given}"
    )
    assert files_of(root) == before
    assert_no_text(report, err)


def test_a_stored_trajectory_equal_under_the_records_reading_is_left_as_stored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pydantic reads a score of -0.0 and 0.0 as one value: a trajectory resubmitted with the other spelling is the stored row to the writer, so nothing is rewritten and the row stays as first written."""

    lines = fresh()
    lines[0]["trajectory"]["queries"][1]["author"]["scores"]["decider-model"] = -0.0
    code, _, err, _ = build(tmp_path, input_file(tmp_path, lines), capsys)
    root = tmp_path / "data" / "public"
    assert (code, err) == (0, [])
    (stored,) = trajectories_of(root, AGENT)
    before = files_of(root)
    changed = fresh()
    changed[0]["trajectory"]["queries"][1]["author"]["scores"]["decider-model"] = 0.0

    code, _, err, report = build(tmp_path, input_file(tmp_path, changed), capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert report.sources[AGENT].trajectories_rewritten == 0
    assert files_of(root) == before
    assert trajectories_of(root, AGENT) == [stored]


def test_a_refused_first_line_keeps_its_source_first_in_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the report's sources come in order of first appearance in the input, the contract's promise, so a refused first line's source stays first and does not fall behind the sources that parsed."""

    lines = [{**RECORDS[3], "messages": []}, *RECORDS[:3]]

    code, _, _, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert list(report.sources) == [CHAT, AGENT]
    assert report.sources[CHAT].sessions_refused == 1


def test_a_tier_whose_data_folder_is_not_there_is_refused_with_nothing_made(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the lock is on the data folder, which the writer never makes, so a tier named under a folder that is not there is refused by name before anything is made; the control: with the folder there the same command builds."""

    root = tmp_path / "nowhere" / "public"

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out) == (1, [])
    assert err == [
        f"root build: {root}: the folder above it is not there: the tier's data folder is there before any tier is built"
    ]
    assert not (tmp_path / "nowhere").exists()

    root.parent.mkdir()
    code, _, err = run(["build", str(root), "--from", str(FIRST)], capsys)
    assert (code, err) == (0, [])
    assert set(files_of(root)) == written_files((AGENT, CHAT), with_tasks=(AGENT,))


def test_a_root_that_is_a_symlink_to_nothing_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a dangling symlink given as the tier is not there to exists() and would meet mkdir's own error, so it is named under the lock as a symlink to no folder, and nothing is written."""

    data = tmp_path / "data"
    data.mkdir()
    root = data / "public"
    root.symlink_to(tmp_path / "gone")

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [f"root build: {root} is a symlink to no folder"],
    )
    assert root.is_symlink()
    assert sorted(path.name for path in data.iterdir()) == ["public"]
    assert not (tmp_path / "gone").exists()


@pytest.mark.parametrize(
    "name",
    [
        "a stored session model, resubmitted",
    ],
)
def test_a_disagreement_names_the_field_and_the_records_value_never_the_stored_one(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a disagreement worded with the stored value in it carried a stored session model and a stored tokenizer into stderr and the report; it names the field and the record's own value, and the stored one stays unsaid."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    if name.startswith("a stored session model"):
        plant_sessions(
            root,
            AGENT,
            [
                row.model_copy(update={"session_model": SENTINEL})
                if row.source_id == "run-0002"
                else row
                for row in sessions_of(root, AGENT)
            ],
        )

    records = input_file(tmp_path, [RECORDS[1]])
    refusal = {"a stored session model, resubmitted": "index_disagrees"}[name]
    before = files_of(root)
    report_file = tmp_path / "report.json"

    code, out, err = run(
        ["build", str(root), "--from", str(records), "--report", str(report_file)],
        capsys,
    )

    assert (code, out) == (1, [])
    report = BuildReport.model_validate_json(report_file.read_bytes())
    assert [problem.name for problem in report.problems] == [refusal]
    assert SENTINEL not in report.model_dump_json()

    assert all(SENTINEL not in line for line in err)
    assert files_of(root) == before


def test_a_stored_session_offered_under_another_source_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the same messages offered under another source written there, so one session sits under two sources; a stored session is looked up by id across the sources and the record refused by the place."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    elsewhere = {
        **RECORDS[1],
        "source": {**RECORDS[1]["source"], "name": "example-else"},
    }

    code, _, err, report = build(tmp_path, input_file(tmp_path, [elsewhere]), capsys)

    assert code == 1
    assert named(report) == [(1, "example-else", "run-0002", "session_elsewhere")]
    assert report.problems[0].detail == "its session is under another source's folder"
    assert files_of(root) == before
    assert_no_text(report, err)


def test_a_report_path_the_system_will_not_stat_ends_the_command_by_its_name_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--report through an alias whose file is a symlink to itself ends `root build` on one line, the command and ELOOP's words, exit 1, never a traceback with the resolved path.

    The report's probe runs before the build's own OS error handler, and the seam words what it
    raises.
    """

    alias = tmp_path / "zzToken414"
    alias.mkdir()
    (alias / "report").symlink_to("report")
    root = tmp_path / "data" / "public"
    root.parent.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thirdviewbench",
            "root",
            "build",
            str(root),
            "--from",
            str(FIRST),
            "--report",
            str(alias / "report"),
        ],
    )

    with pytest.raises(SystemExit) as ending:
        cli.main()

    captured = capsys.readouterr()
    assert ending.value.code == 1
    assert captured.err.splitlines()[-1] == f"root build: {os.strerror(errno.ELOOP)}"
    assert "zzToken414" not in captured.err and "Traceback" not in captured.err
    assert captured.out == ""


# A third session under the second record's shape, unlike the record's and unlike OTHER_MESSAGES.
THIRD_MESSAGES = [
    OTHER_MESSAGES[0],
    {**OTHER_MESSAGES[1], "text": "Rename the label."},
    OTHER_MESSAGES[2],
]


# The second record's key held by the tier as another session, as a dry run and a landing both say it.
KEY_TAKEN = "key_taken: the stored row holds this source id as another session"


# A hand-written session one token under the build's floor and one at it, under o200k_base: a short system line, a question, and
# a reply whose last words set the count, which the floor pin reads back through the repository's counter before either is built.
FLOOR_TURNS = (
    "Answer in the fewest words that are still correct.",
    "Which file holds the retry loop, and what is its cap?",
)
FLOOR_REPLY = (
    "The retry loop lives in client.py, in the function named send; its cap is five attempts, doubling the "
    "wait from one second to a ceiling of sixteen seconds, and a reply with a status of 429 or 503 is the "
    "only kind it retries. Each attempt is logged once, with the wait beside it in seconds, and the last "
    "failure {ending} to the caller."
)
UNDER_THE_FLOOR = FLOOR_REPLY.format(ending="goes")
AT_THE_FLOOR = FLOOR_REPLY.format(ending="is raised")


def floor_session(reply: str) -> list[dict[str, Any]]:
    """run-0002's messages as the floor pin writes them: the system line, the question and the reply."""

    system, question = FLOOR_TURNS
    return [
        {
            "role": "system",
            "text": system,
            "tool_calls": [],
            "kind": "system",
            "provenance": "recorded",
        },
        {
            "role": "user",
            "text": question,
            "tool_calls": [],
            "kind": "human",
            "provenance": "recorded",
        },
        {
            "role": "assistant",
            "text": reply,
            "tool_calls": [],
            "kind": "assistant",
            "provenance": "recorded",
        },
    ]


def test_a_session_brought_twice_in_one_input_keeps_one_trajectory_row_and_refuses_other_queries_by_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One trajectory row per session: a record bringing an earlier line's session under another source id with other queries is refused by the earlier line; one repeating its queries says nothing.

    So the input writes one row. What would drift silently: the later line's queries overwriting
    the earlier's in the table, the file's order deciding which queries a run asked. The same
    source id twice is the key rule's refusal, key_repeated, whatever the queries.
    """

    first = fresh()[0]
    again: dict[str, Any] = {**copy.deepcopy(first), "source_id": "run-0009"}
    other = copy.deepcopy(again)
    edited(other, "trajectory.queries.0.prompt", "Which folder holds the scripts?")
    root = tmp_path / "data" / "public"

    code, out, err, report = build(
        tmp_path, input_file(tmp_path, [*fresh(), other]), capsys
    )

    assert (code, out) == (1, [])
    assert named(report) == [(5, AGENT, "run-0009", "index_disagrees")]
    assert [problem.detail for problem in report.problems] == [
        "line 1 holds this session with other queries than the record"
    ]
    assert err == [
        "line 5: index_disagrees: line 1 holds this session with other queries than the record",
        f"1 problem(s), nothing written under {root}",
    ]
    assert_no_text(report, err)

    code, out, err, report = build(
        tmp_path, input_file(tmp_path, [*fresh(), again]), capsys
    )

    assert (code, err, report.problems) == (0, [], [])
    rows = trajectories_of(root, AGENT)
    assert [row.session_sha256 for row in rows] == [row_for(first).session_sha256]
    assert [query.prompt for query in rows[0].queries] == [
        query["prompt"] for query in first["trajectory"]["queries"]
    ]


def test_a_session_under_the_floor_is_refused_by_line_and_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The owner's floor: a record whose row counts under MIN_SESSION_TOKENS tokens under the tier's tokenizer is refused at the build by its line and the kind session_short, the count and the floor in the detail and no text of it.

    The first record's trajectory names no other session, so the drop leaves no reference
    dangling and the first record is refused by nothing but the file; the same session one
    token longer, at the floor, is kept. The counts are read back through the repository's
    counter before either input is built, so a tokenizer that moved shows here and not as a
    wrong floor.
    """

    under, at = fresh(), fresh()
    under[1]["messages"] = floor_session(UNDER_THE_FLOOR)
    at[1]["messages"] = floor_session(AT_THE_FLOOR)
    assert [row_for(record).tokens for record in (under[1], at[1])] == [
        MIN_SESSION_TOKENS - 1,
        MIN_SESSION_TOKENS,
    ]
    root = tmp_path / "data" / "public"

    code, out, err, report = build(tmp_path, input_file(tmp_path, under), capsys)

    assert (code, out) == (1, [])
    assert named(report) == [(2, AGENT, "run-0002", "session_short")]
    assert [problem.detail for problem in report.problems] == [
        f"{MIN_SESSION_TOKENS - 1} token(s), under the floor of {MIN_SESSION_TOKENS}"
    ]
    assert err == [
        f"line 2: session_short: {MIN_SESSION_TOKENS - 1} token(s), under the floor of {MIN_SESSION_TOKENS}",
        f"1 problem(s), nothing written under {root}",
    ]
    assert_no_text(report, err)
    assert all(
        FLOOR_TURNS[1] not in text and "retry loop" not in text
        for text in [*err, report.model_dump_json()]
    )

    code, out, err, report = build(tmp_path, input_file(tmp_path, at), capsys)

    assert (code, err, report.problems) == (0, [], [])
    rows = {row.source_id: row for row in sessions_of(root, AGENT)}
    assert rows["run-0002"].tokens == MIN_SESSION_TOKENS
    assert [row.session_sha256 for row in trajectories_of(root, AGENT)] == [
        rows["run-0001"].session_sha256
    ]


# A refusal the chain meets at its second file alone, by what the first file lands: the second file's one record, the kind, and how many problems of it the file meets.
CHAINED: dict[str, tuple[dict[str, Any], list[str]]] = {
    "tier facts differ from the tier.yaml the first file writes": (
        {**SECOND_RECORD, "tier": {**SECOND_RECORD["tier"], "seed": 8}},
        ["tier_disagrees"],
    ),
    "source facts differ from the source file the first file writes": (
        {**SECOND_RECORD, "source": {**SECOND_RECORD["source"], "license": "MIT"}},
        ["source_disagrees"],
    ),
    "the row the first file writes holds another session model": (
        {**RECORDS[1], "session_model": "other-model"},
        ["index_disagrees"],
    ),
    "a session the first file lands is brought under another source": (
        {**RECORDS[3], "source_id": "chat-0002", "messages": RECORDS[1]["messages"]},
        ["session_elsewhere"],
    ),
    "a key the first file lands is brought as another session": (
        {**RECORDS[1], "messages": OTHER_MESSAGES},
        ["key_taken"],
    ),
    # tier.yaml holds the first file's tokenizer as a fact and counts under it: two lines, one of each kind.
    "the tokenizer tier.yaml takes from the first file is not the second's": (
        {**SECOND_RECORD, "tier": {**SECOND_RECORD["tier"], "tokenizer": "words"}},
        ["tier_disagrees", "tokenizer_disagrees"],
    ),
}


def dry_run(
    tmp_path: Path, files: list[Path], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The dry run over the files against the public tier under tmp_path/data: its exit code, its stdout lines, its stderr lines."""

    root = tmp_path / "data" / "public"
    root.parent.mkdir(exist_ok=True)

    return run(["build", str(root), "--dry-run", *map(str, files)], capsys)


def failing_read(monkeypatch: pytest.MonkeyPatch, denied: Path) -> None:
    """Path.read_bytes refused by the system's permission error at `denied`, every other read as it is."""

    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self == denied:
            raise PermissionError(errno.EACCES, "Permission denied")

        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def test_a_dry_run_over_several_files_names_every_refusal_by_file_line_and_kind_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chain of landings met key_taken on its first file only once it had started: the dry run holds every file against the tier as the files before it would leave it and reports every kind by file position, line and kind.

    By the build's own cut, hash and checks. Nothing is written and no file rewritten; no path,
    source name, source id or message text reaches a line; and the chain of real landings, the
    oracle, says the same of each file.
    """

    build(tmp_path, FIRST, capsys)
    data = tmp_path / "data"
    root = data / "public"
    disagreeing = fresh()
    disagreeing[3]["tier"]["seed"] = 8
    files = [
        input_file(tmp_path, [{**RECORDS[1], "messages": OTHER_MESSAGES}], "1.jsonl"),
        input_file(
            tmp_path,
            [
                CHAINED[
                    "a session the first file lands is brought under another source"
                ][0]
            ],
            "2.jsonl",
        ),
        input_file(tmp_path, disagreeing, "3.jsonl"),
        input_file(tmp_path, ["{"], "4.jsonl"),
        input_file(tmp_path, [{**RECORDS[1], "source_id": "run-0005"}], "5.jsonl"),
        input_file(
            tmp_path,
            [{**RECORDS[1], "source_id": "run-0005", "messages": OTHER_MESSAGES}],
            "6.jsonl",
        ),
        input_file(
            tmp_path,
            [{**RECORDS[1], "source_id": "run-0005", "messages": THIRD_MESSAGES}],
            "7.jsonl",
        ),
    ]
    before = files_of(data)
    stats = stats_of(root)

    code, out, err = dry_run(tmp_path, files, capsys)

    assert code == 1
    assert out == [
        "file 1 of 7: 1 record(s), 1 problem(s): key_taken 1",
        "file 2 of 7: 1 record(s), 1 problem(s): session_elsewhere 1",
        "file 3 of 7: 4 record(s), 1 problem(s): tier_disagrees 1",
        "file 4 of 7: 1 record(s), 1 problem(s): not_a_record 1",
        "file 5 of 7: 1 record(s), 0 problem(s)",
        "file 6 of 7: 1 record(s), 0 problem(s)",
        "file 7 of 7: 1 record(s), 1 problem(s): key_taken 1",
    ]
    assert err == [
        f"file 1 of 7: line 1: {KEY_TAKEN}",
        "file 2 of 7: line 1: session_elsewhere: its session is under another source's folder",
        "file 3 of 7: line 4: tier_disagrees: the tier facts differ from line 1's",
        "file 4 of 7: line 1: not_a_record: json_invalid",
        f"file 7 of 7: line 1: {KEY_TAKEN}",
        f"5 problem(s) over 7 file(s), nothing written under {root}",
    ]
    assert (files_of(data), stats_of(root)) == (before, stats)
    for line in [*out, *err[:-1]]:
        assert str(tmp_path) not in line
        assert all(value not in line for value in [AGENT, CHAT, "run-000", "chat-000"])
        assert all(text not in line for text in [*TEXTS, "Rename the tag."])

    landed = [build(tmp_path, path, capsys)[0] for path in files[4:6]]
    code, _, err, report = build(tmp_path, files[6], capsys)

    assert landed == [0, 0]
    assert (code, err[0], named(report)) == (
        1,
        f"line 1: {KEY_TAKEN}",
        [(1, AGENT, "run-0005", "key_taken")],
    )


@pytest.mark.parametrize("name", list(CHAINED))
def test_a_refusal_the_chain_meets_at_its_second_file_is_the_dry_runs_line(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A refusal the second landing meets by what the first landed is the dry run's line for the second file, with the first file clean and the root not made.

    A source file, a row, a session or tier.yaml; the two real landings in
    order are the oracle, their lines equal word for word after the file prefix.
    """

    record, kinds = CHAINED[name]
    first = input_file(tmp_path, fresh(), "first.jsonl")
    second = input_file(tmp_path, [record], "second.jsonl")
    root = tmp_path / "data" / "public"
    counted = ", ".join(f"{kind} {kinds.count(kind)}" for kind in dict.fromkeys(kinds))

    code, out, err = dry_run(tmp_path, [first, second], capsys)

    assert code == 1
    assert out == [
        "file 1 of 2: 4 record(s), 0 problem(s)",
        f"file 2 of 2: 1 record(s), {len(kinds)} problem(s): {counted}",
    ]
    assert err[-1] == (
        f"{len(kinds)} problem(s) over 2 file(s), nothing written under {root}"
    )
    assert not root.exists()

    landed, _, _, _ = build(tmp_path, first, capsys)
    refused, _, said, report = build(tmp_path, second, capsys)

    assert (landed, refused) == (0, 1)
    assert [problem.name for problem in report.problems] == kinds
    assert err[:-1] == [f"file 2 of 2: {line}" for line in said[:-1]]


def test_a_clean_dry_run_exits_0_makes_no_folder_and_rewrites_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run that made the root, staged a part or rewrote a byte would be a landing: over a missing root the folder stays missing, and over a built tier every file's inode and time stay.

    The second file builds onto what the first lands; each file is said clean with exit 0,
    as the two real landings are.
    """

    root = tmp_path / "data" / "public"
    clean = (
        0,
        [
            "file 1 of 2: 4 record(s), 0 problem(s)",
            "file 2 of 2: 1 record(s), 0 problem(s)",
        ],
        [],
    )

    assert dry_run(tmp_path, [FIRST, SECOND], capsys) == clean
    assert not root.exists()

    landed = [build(tmp_path, path, capsys)[0] for path in (FIRST, SECOND)]
    before = files_of(root)
    stats = stats_of(root)

    assert landed == [0, 0]
    assert dry_run(tmp_path, [FIRST, SECOND], capsys) == clean
    assert (files_of(root), stats_of(root)) == (before, stats)


def test_a_refused_file_lands_nothing_for_the_files_after_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The landing refuses a file whole on one malformed line, so a later file bringing its key as another session is clean, as the two real landings say: the refused file's records reach no later check."""

    first = input_file(tmp_path, [RECORDS[1], "{"], "first.jsonl")
    second = input_file(
        tmp_path, [{**RECORDS[1], "messages": OTHER_MESSAGES}], "second.jsonl"
    )
    root = tmp_path / "data" / "public"

    code, out, err = dry_run(tmp_path, [first, second], capsys)

    assert (code, out, err) == (
        1,
        [
            "file 1 of 2: 2 record(s), 1 problem(s): not_a_record 1",
            "file 2 of 2: 1 record(s), 0 problem(s)",
        ],
        [
            "file 1 of 2: line 2: not_a_record: json_invalid",
            f"1 problem(s) over 2 file(s), nothing written under {root}",
        ],
    )
    assert not root.exists()
    assert [build(tmp_path, path, capsys)[0] for path in (first, second)] == [1, 0]


def test_a_file_the_system_will_not_read_keeps_its_position_and_the_rest_are_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read the system refuses mid-batch is that file's own line, the flag and the error's kind at its position, never the path, and the files before and after it are still checked; the real landing of it is `root build: --from:` and the kind."""

    denied = input_file(tmp_path, fresh(), "denied.jsonl")
    root = tmp_path / "data" / "public"
    failing_read(monkeypatch, denied)

    code, out, err = dry_run(tmp_path, [FIRST, denied, FIRST], capsys)

    assert (code, out, err) == (
        1,
        [
            "file 1 of 3: 4 record(s), 0 problem(s)",
            "file 2 of 3: 0 record(s), 1 problem(s)",
            "file 3 of 3: 4 record(s), 0 problem(s)",
        ],
        [
            f"file 2 of 3: --dry-run: {os.strerror(errno.EACCES)}",
            f"1 problem(s) over 3 file(s), nothing written under {root}",
        ],
    )
    assert not root.exists()

    code, _, said = run(["build", str(root), "--from", str(denied)], capsys)

    assert (code, said) == (1, [f"root build: --from: {os.strerror(errno.EACCES)}"])


def test_a_dry_run_beside_a_report_is_a_usage_error_with_no_report_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run writes nothing, the report included, so the two flags together end the command as a usage error before any read, with no report file and no root made."""

    root = tmp_path / "data" / "public"
    root.parent.mkdir()
    report = tmp_path / "report.json"

    code, out, err = run(
        ["build", str(root), "--dry-run", str(FIRST), "--report", str(report)], capsys
    )

    assert (code, out) == (2, [])
    assert err[-1].endswith("--report: a dry run writes nothing, the report included")
    assert not report.exists()
    assert not root.exists()


def test_a_dry_run_names_a_place_the_plan_cannot_take_by_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The landing refuses a folder at a table's destination before its first write, so the dry run names it for each file whose plan meets it, both here, since each plans the table, and writes nothing."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (root / "sources" / AGENT / "tasks.parquet").unlink()
    (root / "sources" / AGENT / "tasks.parquet").mkdir()
    before = files_of(root)

    code, out, err = dry_run(tmp_path, [SECOND, FIRST], capsys)

    assert code == 1
    assert out == [
        "file 1 of 2: 1 record(s), 1 problem(s)",
        "file 2 of 2: 4 record(s), 1 problem(s)",
    ]
    assert err == [
        "file 1 of 2: tasks table 1 of 1 of the plan: its place is there and no file",
        "file 2 of 2: tasks table 1 of 1 of the plan: its place is there and no file",
        f"2 problem(s) over 2 file(s), nothing written under {root}",
    ]
    assert files_of(root) == before


def test_a_repeated_dry_run_flag_keeps_every_file_given(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second --dry-run adds its files after the first's, as the usage reads, rather than replacing them in silence."""

    root = tmp_path / "data" / "public"
    root.parent.mkdir()

    code, out, err = run(
        ["build", str(root), "--dry-run", str(FIRST), "--dry-run", str(SECOND)], capsys
    )

    assert (code, out, err) == (
        0,
        [
            "file 1 of 2: 4 record(s), 0 problem(s)",
            "file 2 of 2: 1 record(s), 0 problem(s)",
        ],
        [],
    )


def test_a_trajectory_brought_again_with_other_queries_is_rewritten_by_the_dry_run_and_the_landing_alike(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second file bringing a session's trajectory with other queries rewrites its row: the dry run says both files clean, as the two real landings do.

    Before, the per-row hash refused the second file; no hash holds a row now.
    """

    lines = fresh()
    other = {**lines[0]["trajectory"]}
    other["queries"] = [
        {**other["queries"][0], "prompt": "And the lib folder."},
        *other["queries"][1:],
    ]
    first = input_file(tmp_path, lines, "first.jsonl")
    second = input_file(tmp_path, [{**lines[0], "trajectory": other}], "second.jsonl")

    code, out, err = dry_run(tmp_path, [first, second], capsys)

    assert (code, out, err) == (
        0,
        [
            "file 1 of 2: 4 record(s), 0 problem(s)",
            "file 2 of 2: 1 record(s), 0 problem(s)",
        ],
        [],
    )

    landed, _, _, _ = build(tmp_path, first, capsys)
    again, said, _, rewritten = build(tmp_path, second, capsys)

    assert (landed, again) == (0, 0)
    assert said[0].startswith(
        "source 1 of 1: 0 session(s) written, 1 already present, 0 trajectory(ies) written, 1 rewritten"
    )
    assert rewritten.sources[AGENT].trajectories_rewritten == 1


def test_a_batch_of_empty_files_reads_no_tier_as_an_empty_landing_reads_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A landing of an empty input writes nothing and reads no tier, so a batch of empty files against a missing data folder is clean too; one file with a record in the batch meets the tier's own refusal, as its landing would."""

    root = tmp_path / "nowhere" / "public"
    empty = input_file(tmp_path, [], "empty.jsonl")

    assert run(["build", str(root), "--dry-run", str(empty)], capsys) == (
        0,
        ["file 1 of 1: 0 record(s), 0 problem(s)"],
        [],
    )
    assert run(["build", str(root), "--from", str(empty)], capsys) == (
        0,
        ["0 record(s), nothing written"],
        [],
    )

    code, out, err = run(
        ["build", str(root), "--dry-run", str(empty), str(FIRST)], capsys
    )
    refused, _, said = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, refused) == (1, [], 1)
    assert err == said
    assert err[0].startswith(f"root build: {root}: the folder above it is not there")


def spelled_root(tmp_path: Path) -> tuple[Path, int, int]:
    """The public tier spelled through a folder dev and `..`, with dev's position among the spelling's components and their count."""

    spelled = tmp_path / "data" / "dev" / ".." / "public"
    parts = spelled.parts[1:]

    return spelled, parts.index("dev") + 1, len(parts)


def test_a_root_spelled_through_a_folder_and_dotdot_reads_the_tier_the_landing_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A spelling handed to the system as typed resolves `..` as the landing's does: through a folder that is there, the dry run reads data/public and refuses what the landing refuses, on the same line, under the spelling."""

    build(tmp_path, FIRST, capsys)
    data = tmp_path / "data"
    (data / "dev").mkdir()
    spelled, _, _ = spelled_root(tmp_path)
    records = input_file(
        tmp_path, [{**RECORDS[1], "messages": OTHER_MESSAGES}], "taken.jsonl"
    )
    before = files_of(data)

    code, out, err = run(["build", str(spelled), "--dry-run", str(records)], capsys)
    refused, _, said = run(["build", str(spelled), "--from", str(records)], capsys)

    assert (code, out, err) == (
        1,
        ["file 1 of 1: 1 record(s), 1 problem(s): key_taken 1"],
        [
            f"file 1 of 1: line 1: {KEY_TAKEN}",
            f"1 problem(s) over 1 file(s), nothing written under {spelled}",
        ],
    )
    assert (refused, said[0]) == (1, f"line 1: {KEY_TAKEN}")
    assert files_of(data) == before


def test_a_folder_on_the_way_that_is_not_there_is_the_one_spelling_a_dry_run_refuses_on_its_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A landing makes a missing folder on the way to the root before it reads, and a dry run makes nothing, so it refuses the spelling by the folder's position instead of guessing the system's answer, while the landing of the same spelling goes on."""

    build(tmp_path, FIRST, capsys)
    data = tmp_path / "data"
    spelled, position, count = spelled_root(tmp_path)
    before = files_of(data)

    code, out, err = run(["build", str(spelled), "--dry-run", str(FIRST)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [
            f"root build: {spelled}: folder {position} of {count} on the way to it is not there: a landing makes it, a dry run does not"
        ],
    )
    assert not (data / "dev").exists()
    assert files_of(data) == before

    landed, _, said = run(["build", str(spelled), "--from", str(FIRST)], capsys)

    assert (landed, said) == (0, [])


@pytest.mark.parametrize(
    ("on_the_way", "said"),
    [
        (
            "a file where the folder on the way would be",
            "{spelled}: folder {position} of {count} on the way to it is a file, not a folder",
        ),
        (
            "a dangling link at the root behind a folder that is there",
            "{spelled} is a symlink to no folder",
        ),
    ],
)
def test_a_root_spelled_through_what_the_landing_cannot_make_is_refused_as_the_landing_refuses(
    on_the_way: str, said: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file on the way, or a link to no folder at the root, is what no landing makes a folder of, so both the landing and the dry run end on the same line before any read, asked of the system through the spelling, and make nothing."""

    data = tmp_path / "data"
    data.mkdir()
    spelled, position, count = spelled_root(tmp_path)
    if on_the_way.startswith("a file"):
        (data / "dev").write_text("not a folder\n", encoding="utf-8")
    else:
        (data / "dev").mkdir()
        (data / "public").symlink_to(tmp_path / "gone")
    line = "root build: " + said.format(spelled=spelled, position=position, count=count)
    entries = sorted(path.name for path in data.iterdir())

    dry = run(["build", str(spelled), "--dry-run", str(FIRST)], capsys)
    landing = run(["build", str(spelled), "--from", str(FIRST)], capsys)

    assert dry == (1, [], [line])
    assert landing == dry
    assert sorted(path.name for path in data.iterdir()) == entries


def test_a_root_spelled_through_a_link_and_dotdot_lands_where_the_system_reads_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The system reads data/link/../public through the link, to the folder beside the link's target, while a part minted by its folder's letters would fold the link away.

    The landing stages each part beside its final path as the system reads it and lands there;
    the dry run before and after says what the landing says.
    """

    (tmp_path / "alternate" / "child").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    (data / "link").symlink_to(Path("..") / "alternate" / "child")
    spelled = data / "link" / ".." / "public"
    landed_root = tmp_path / "alternate" / "public"
    taken = input_file(
        tmp_path, [{**RECORDS[1], "messages": OTHER_MESSAGES}], "taken.jsonl"
    )

    clean = run(["build", str(spelled), "--dry-run", str(FIRST)], capsys)
    landing = run(["build", str(spelled), "--from", str(FIRST)], capsys)

    assert clean == (0, ["file 1 of 1: 4 record(s), 0 problem(s)"], [])
    assert (landing[0], landing[2]) == (0, [])
    assert set(files_of(landed_root)) == written_files(
        (AGENT, CHAT), with_tasks=(AGENT,)
    )
    assert not (data / "public").exists()

    code, _, err = run(["build", str(spelled), "--dry-run", str(taken)], capsys)
    refused, _, said = run(["build", str(spelled), "--from", str(taken)], capsys)

    assert (code, err[0]) == (1, f"file 1 of 1: line 1: {KEY_TAKEN}")
    assert (refused, said[0]) == (1, f"line 1: {KEY_TAKEN}")


# A pick's repository hash and another, hand-written in the hash's 64 hex digits.
REPO_SHA256 = "0123456789abcdef" * 4
ANOTHER_REPO_SHA256 = "fedcba9876543210" * 4


def picked_under(repo: str | None) -> dict[str, Any]:
    """The second agent record picked as PICK's run, from the repository `repo` hashes, None for a run with no repository."""

    return {**RECORDS[1], "picked": {**PICK, "repo_sha256": repo}}


@pytest.mark.parametrize(
    ("stored", "brought"),
    [
        (None, REPO_SHA256),
        (REPO_SHA256, ANOTHER_REPO_SHA256),
        (REPO_SHA256, None),
    ],
    ids=["no hash, then a hash", "a hash, then another", "a hash, then none"],
)
def test_a_session_resubmitted_under_another_repo_sha256_is_refused_by_field_and_the_row_stands(
    stored: str | None,
    brought: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a session resubmitted under a pick naming another repository hash landed with exit 0 and its row kept the old hash; it is index_disagrees by the field, nothing moves, and the same pick again is present."""

    first = input_file(
        tmp_path,
        [RECORDS[0], picked_under(stored), RECORDS[2], RECORDS[3]],
        "first.jsonl",
    )
    code, _, err, report = build(tmp_path, first, capsys)
    assert (code, err, report.problems) == (0, [], [])
    root = tmp_path / "data" / "public"
    before = files_of(root)

    again = input_file(tmp_path, [picked_under(brought)], "again.jsonl")
    code, out, err, report = build(tmp_path, again, capsys)

    assert (code, out) == (1, [])
    assert named(report) == [(1, AGENT, "run-0002", "index_disagrees")]
    assert (
        report.problems[0].detail
        == "the stored row holds this session with another repo_sha256 than the record"
    )
    assert_no_text(report, err)
    assert files_of(root) == before

    same = input_file(tmp_path, [picked_under(stored)], "same.jsonl")
    code, out, err, report = build(tmp_path, same, capsys)

    assert (code, err, report.problems) == (0, [], [])
    assert out[0].startswith("source 1 of 1: 0 session(s) written, 1 already present")
    assert files_of(root) == before

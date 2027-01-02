"""thirdviewbench root build against a damaged stored tier: no stored value in a refusal, sessions by source and id, every admitted text through the YAML round trip and the table, a tampered row refused by the store's contract, each derived figure held.

One stderr line per problem.

Nothing of the input's own values in a detail or on stderr either: the source id, the
tokenizer, the session model.
"""

import json
import re
from pathlib import Path

import pytest
import yaml
from helpers.contracts import SELECTION, place_among
from helpers.root_build import (
    AGENT,
    CHAT,
    FIRST,
    RECORDS,
    SECOND,
    SECOND_RECORD,
    SENTINEL,
    assert_no_text,
    build,
    files_of,
    fresh,
    input_file,
    named,
    plant,
    plant_sessions,
    plant_tier_file,
    row_for,
    run,
    sessions_of,
    trajectories_of,
    written_files,
)

import thirdviewbench.data.build.folder.documents as documents_module
from thirdviewbench.contracts.build import BuildRecord, BuildReport
from thirdviewbench.contracts.refusal import RefusalError, first_place
from thirdviewbench.contracts.root import (
    MODEL_ID,
    SOURCE_ID,
    SOURCE_NAME,
    Source,
    SourceIdReason,
)
from thirdviewbench.contracts.store import SessionRow, TierFile
from thirdviewbench.data.build.build.tier import DERIVED
from thirdviewbench.readers.json_text import NESTING
from thirdviewbench.readers.strict_yaml import loaded_yaml

# Texts the contract admits that a YAML dump with raw unicode, or a plain scalar, would read back otherwise.
TEXTS: dict[str, str] = {
    "a next line": "one\u0085two",
    "a line separator": "one\u2028two",
    "a paragraph separator": "one\u2029two",
    "a byte order mark inside": "one\ufefftwo",
    "a lone combining mark": "\u0301",
    "a CRLF inside": "one\r\ntwo",
    "a tab-led line": "\tled",
    "a leading document marker": "--- one",
}

# Two stored counts a validator would interpolate into its sentence.
TURNS, USER_TURNS = 73415, 83415

# A JSON line nested one past the loader's bound, which decides where the interpreter's own depth did before.
DEEP = b"[" * (NESTING + 1) + b"]" * (NESTING + 1) + b"\n"

# A sentence of a record's own that no detail and no stderr line may carry, as a drafter id, a tokenizer or a source id.
PLANTED = "could this reader take the answer from the first screen"

# Per derived field, the edit to run-0002's stored row and how the build meets it: a field the row's own contract holds to the messages is refused at the read by place and kind.
# One the record is held to is a disagreement, said with the record's value for a count the writer measured and without one for a boolean.
# The row is plain: tokens 127, turns 3, human_turns 1, no cut, both booleans False.
FIGURES: dict[str, tuple[object, str]] = {
    "tokens": (
        99,
        "the stored row holds this session with another tokens than the record's 127",
    ),
    "tool_outputs_truncated": (
        1,
        "tool_outputs_truncated: is not the count of cut outputs among the messages",
    ),
    "tokens_dropped": (5, "tokens_dropped: is not the sum of the cuts' dropped tokens"),
    "turns": (4, "turns: is not the messages' count"),
    "human_turns": (
        0,
        "human_turns: is not the count of human turns among the messages",
    ),
    "dictated_format": (
        True,
        "the stored row holds this session with another dictated_format than the record",
    ),
    "own_format_instruction": (
        True,
        "the stored row holds this session with another own_format_instruction than the record",
    ),
}

# The derived fields the row's own contract holds to the messages, refused at the read.
HELD_BY_THE_ROW = {"tool_outputs_truncated", "tokens_dropped", "turns", "human_turns"}

# The control characters a source id is refused for.
CONTROLS = {
    "NUL": "\x00",
    "LF": "\n",
    "CR": "\r",
    "TAB": "\t",
    "ESC": "\x1b",
    "DEL": "\x7f",
}

# The example tier's tier.yaml, the one stored document the writer reads back whole.
EXAMPLE_TIER = (
    Path(__file__).parent / "data" / "root" / "store" / "data" / "public" / "tier.yaml"
).read_bytes()


def rewritten(root: Path, source: str, source_id: str, **changes: object) -> None:
    """The source's sessions table rewritten with the row under the source id changed in the fields given, the row's contract not asked, so a planted figure reaches the file."""

    plant_sessions(
        root,
        source,
        [
            row.model_copy(update=changes) if row.source_id == source_id else row
            for row in sessions_of(root, source)
        ],
    )


def test_a_stored_row_a_validator_refuses_is_named_by_place_and_kind_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a stored row whose human turns exceed its turns refused with both counts in the validator's sentence.

    A stored refusal carries the file, the row's position, the place and the kind, whatever
    validator fires, and the counts reach no output.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    rewritten(root, AGENT, "run-0002", human_turns=USER_TURNS)
    before = files_of(root)
    report = tmp_path / "second-report.json"

    code, out, err = run(
        ["build", str(root), "--from", str(SECOND), "--report", str(report)], capsys
    )

    assert (code, out) == (1, [])
    assert err == [
        f"root build: sources/{AGENT}/sessions.parquet: row 2: human_turns: exceeds turns: run root check"
    ]
    assert not report.exists()
    assert files_of(root) == before
    assert all(str(USER_TURNS) not in line for line in [*out, *err])


def test_a_session_brought_under_another_source_beside_its_own_sources_record_is_refused_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: run-0002's messages under example-else beside another record of its own source taken as bringing the session, or a lookup by id alone refusing both.

    The bringer is refused by the place, and the batch writes nothing, the other record with it.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    elsewhere = {
        **RECORDS[1],
        "source": {**RECORDS[1]["source"], "name": "example-else"},
    }

    code, _, err, report = build(
        tmp_path, input_file(tmp_path, [elsewhere, SECOND_RECORD]), capsys
    )

    assert code == 1
    assert named(report) == [(1, "example-else", "run-0002", "session_elsewhere")]
    assert files_of(root) == before
    assert_no_text(report, err)


@pytest.mark.parametrize("name", list(TEXTS))
def test_every_text_the_contract_admits_survives_the_yaml_round_trip_and_the_table(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a source's license holding a next-line character written raw and read back as a space, the rerun refusing the source as changed, or a query prompt changed on its way through the table.

    Every text is written escaped or stored whole and read back as written.

    The license takes the text under a private tier, since a public one admits the closed
    allow list's spellings alone.
    """

    text = TEXTS[name]
    lines = fresh()
    lines[0]["trajectory"]["queries"][0]["prompt"] = text
    for record in lines[:3]:
        record["source"]["license"] = text
        record["source"]["tier"] = "private"

    records = input_file(tmp_path, lines)
    root = tmp_path / "data" / "public"

    code, _, err, report = build(tmp_path, records, capsys)

    assert (code, err, report.problems) == (0, [], [])
    (trajectory,) = trajectories_of(root, AGENT)
    assert trajectory.queries[0].prompt == text
    source = Source.model_validate(
        loaded_yaml((root / "sources" / AGENT / "source.yaml").read_bytes())
    )
    assert source.root.license == text
    before = files_of(root)
    code, _, err, report = build(tmp_path, records, capsys)
    assert (code, err, report.problems) == (0, [], [])
    assert files_of(root) == before


def test_a_document_the_loader_would_read_back_otherwise_is_refused_by_its_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the writer reads every YAML document back before trusting it; should the dump ever lose a character, tier.yaml is refused naming the field, never the text, and nothing is written."""

    real = yaml.dump

    def lossy(document: object, **options: object) -> str:
        return real(document, **options).replace("o200k_base", "o200k")

    monkeypatch.setattr(documents_module.yaml, "dump", lossy)
    root = tmp_path / "data" / "public"

    code, _, err, report = build(tmp_path, FIRST, capsys)

    assert code == 1
    assert [(problem.name, problem.detail) for problem in report.problems] == [
        (
            "yaml_unwritable",
            f"the tier file's text at {place_among(TierFile.model_fields, 'tokenizer', 'field')} does not survive the YAML round trip",
        ),
    ]
    assert not root.exists()
    assert all("o200k" not in line for line in err)


def test_a_record_with_a_lone_surrogate_in_its_id_is_refused_and_the_report_still_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a record refused by the contract still had its surrogate id recovered into the problem, and writing the report raised with none written; only values the contract admits are repeated, so the report is written."""

    line = json.dumps({**RECORDS[1], "source_id": "\ud800"}, ensure_ascii=True)
    records = tmp_path / "records.jsonl"
    records.write_text(line + "\n", encoding="utf-8")
    report_file = tmp_path / "report.json"
    root = tmp_path / "data" / "public"
    root.parent.mkdir()

    code, out, err = run(
        ["build", str(root), "--from", str(records), "--report", str(report_file)],
        capsys,
    )

    assert (code, out) == (1, [])
    report = BuildReport.model_validate_json(report_file.read_bytes())
    assert named(report) == [(1, None, None, "not_a_record")]
    assert err[0] == "line 1: not_a_record: json_invalid"
    assert not root.exists()


def test_a_stored_row_whose_messages_changed_under_its_id_is_refused_before_any_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a stored row edited under its id, with the counts unchanged, taken as stored, the mismatch left to root check.

    The row's contract hashes the messages against the id on every read, and the tier is refused
    by the row's place and kind.
    """

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    (row,) = [row for row in sessions_of(root, AGENT) if row.source_id == "run-0002"]
    changed = row.messages[1].model_copy(update={"text": "Rename the folder."})
    rewritten(
        root, AGENT, "run-0002", messages=[row.messages[0], changed, *row.messages[2:]]
    )
    before = files_of(root)

    code, out, err = run(["build", str(root), "--from", str(SECOND)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [
            f"root build: sources/{AGENT}/sessions.parquet: row 2: session_sha256: is not the sha256 of the messages' id bytes: run root check"
        ],
    )
    assert files_of(root) == before


def test_a_tokenizer_outside_the_counters_is_refused_by_place_on_every_record_and_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a tokenizer the writer has no counter for was refused in the counter's words, which spelled the name back, and once left the other records under it out of the per-source accounting.

    The name is a member of the closed set the loader declares, so each record is refused by
    place, the sentence reaches nothing, and every refused record counts under its source.
    """

    lines = fresh()
    for record in lines:
        record["tier"]["tokenizer"] = PLANTED

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert [problem.name for problem in report.problems] == ["not_a_record"] * 4
    assert all(
        problem.detail.startswith("tier.tokenizer: Input should be 'words', ")
        for problem in report.problems
    )
    assert PLANTED not in report.model_dump_json()
    assert all(PLANTED not in line for line in err)
    assert {
        source: counts.sessions_refused for source, counts in report.sources.items()
    } == {
        AGENT: 3,
        CHAT: 1,
    }


def test_a_chat_record_giving_session_model_as_null_writes_a_row_holding_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a chat record may give session_model as null, which its row holds as None, the one form a chat session has, so a rerun giving it or leaving it out is the same session."""

    lines = fresh()
    lines[3]["session_model"] = None
    root = tmp_path / "data" / "public"

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, err, report.problems) == (0, [], [])
    (row,) = sessions_of(root, CHAT)
    assert row.session_model is None
    again, _, _, report = build(tmp_path, FIRST, capsys)
    assert (again, report.sources[CHAT].sessions_present) == (0, 1)


def test_a_line_nested_past_the_depth_is_a_refused_record_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a JSON line nested past the loader's bound, ten thousand arrays in the incident, ended the writer with a RecursionError from the decoder on CPython 3.13 and parsed on 3.14.

    The decoder names a refused line's session; it is the decode failure it is on every
    interpreter, the line refused with no names and nothing quoted.
    """

    records = tmp_path / "records.jsonl"
    records.write_bytes(DEEP)
    root = tmp_path / "data" / "public"
    root.parent.mkdir()

    code, out, err, report = build(tmp_path, records, capsys)

    assert (code, out) == (1, [])
    assert named(report) == [(1, None, None, "not_a_record")]
    assert err[0] == "line 1: not_a_record: json_invalid"
    assert not root.exists()


@pytest.mark.parametrize(
    "content",
    [
        b"\xff\n",
        b'{"tokens": ' + b"1" * 4500 + b"}\n",
        b"\xef\xbb\xbf" + json.dumps(RECORDS[1]).encode("utf-8") + b"\n",
        (json.dumps(RECORDS[1]) + "\n").encode("utf-16"),
        json.dumps({**RECORDS[1], "source_id": "\ud800"}, ensure_ascii=True).encode(
            "utf-8"
        )
        + b"\n",
        json.dumps({**RECORDS[1], PLANTED: "\ud800"}, ensure_ascii=True).encode("utf-8")
        + b"\n",
    ],
    ids=[
        "a byte that is no UTF-8",
        "a number of 4,500 digits",
        "a record behind a byte order mark",
        "a file in UTF-16",
        "a lone surrogate escape in the id",
        "a planted key beside a lone surrogate",
    ],
)
def test_a_line_pydantics_parser_refuses_is_a_refused_record_named_by_kind_alone(
    content: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the record reader once decoded a line through Python's json, which takes a byte order mark, a number of any size and a lone surrogate escape that pydantic's parser refuses, so one line read two ways.

    Each shape is one refused record, json_invalid, no name recovered from it, nothing written.
    """

    records = tmp_path / "records.jsonl"
    records.write_bytes(content)
    root = tmp_path / "data" / "public"
    root.parent.mkdir()

    code, out, err, report = build(tmp_path, records, capsys)

    assert (code, out) == (1, [])
    assert named(report)[0] == (1, None, None, "not_a_record")
    assert all(problem.name == "not_a_record" for problem in report.problems)
    assert err[0] == "line 1: not_a_record: json_invalid"
    assert PLANTED not in report.model_dump_json()
    assert not root.exists()


@pytest.mark.parametrize(
    ("placement", "first", "detail"),
    [
        (
            "an agentic record without its session model",
            (1, AGENT, "run-0001", "not_a_record"),
            "session_model: is missing, the source is agentic",
        ),
        (
            "a chat record with a session model",
            (4, CHAT, "chat-0001", "not_a_record"),
            "session_model: is given, the source is chat",
        ),
    ],
    ids=[
        "an agentic record without its session model",
        "a chat record with a session model",
    ],
)
def test_a_record_against_its_sources_session_model_rule_is_refused_by_the_rules_own_sentence(
    placement: str,
    first: tuple[int, str, str, str],
    detail: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The session-model rule is a RuleError of the record contract: the problem's detail is the field and the rule's fixed sentence, as the shared renderer writes it, with none of the record's values."""

    lines = fresh()
    if placement == "an agentic record without its session model":
        del lines[0]["session_model"]
    else:
        lines[3]["session_model"] = "example-model"

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert named(report)[0] == first
    assert report.problems[0].detail == detail
    assert detail in err[0]


def test_a_planted_drafter_id_is_refused_by_its_place_in_the_trajectory_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a query author's id once reached the problem's detail, a newline in it splitting the stderr line.

    An id with whitespace is outside the model id's shape and refused by the record contract at
    the author's place. The id is in neither the report nor stderr.
    """

    planted = PLANTED + "\nmodel"
    name = "not_a_record"
    detail = f"trajectory.queries.1.author.model.id: String should match pattern '^{MODEL_ID}$'"
    lines = fresh()
    lines[0]["trajectory"]["queries"][1]["author"]["id"] = planted

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert named(report)[0] == (1, AGENT, "run-0001", name)
    assert report.problems[0].detail == detail
    assert planted not in report.model_dump_json()
    assert all(planted not in line for line in err)
    assert len(err) == len(report.problems) + 1


@pytest.mark.parametrize(
    "placement",
    ["a message's text", "a tool call's argument", "a tool call's argument key"],
)
def test_a_lone_surrogate_is_refused_alike_by_both_forms_of_write(
    placement: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a record built in memory with a lone surrogate in a text passed the contract and raised when its row or the report was written, where the JSON Lines form refused it.

    The contract refuses every text UTF-8 cannot carry, a call's argument key included, which the
    walk once passed over.
    """

    record = json.loads(json.dumps(RECORDS[3]))
    # The place as the renderer writes it: a key by its position among the keys, never its text.
    place = {
        "a message's text": "messages.0.text",
        "a tool call's argument": "messages.1.tool_calls.0.arguments key 1 of 1",
        "a tool call's argument key": "messages.1.tool_calls.0.arguments key 1 of 1, [key]",
    }[placement]
    if placement == "a message's text":
        record["messages"][0]["text"] = "one\ud800two"
    elif placement == "a tool call's argument":
        record["messages"][1]["tool_calls"] = [
            {"name": "ls", "arguments": {"path": "\ud800"}}
        ]
    else:
        record["messages"][1]["tool_calls"] = [
            {"name": "ls", "arguments": {"pa\ud800th": "."}}
        ]

    with pytest.raises(RefusalError) as raised:
        BuildRecord.model_validate(record)
    first = raised.value.error.errors()[0]
    assert first["msg"] == "Value error, is not valid Unicode"
    assert first_place(raised.value) == place

    line = json.dumps(record, ensure_ascii=True)
    records = tmp_path / "records.jsonl"
    records.write_text(line + "\n", encoding="utf-8")
    root = tmp_path / "data" / "public"
    root.parent.mkdir()
    code, _, _, report = build(tmp_path, records, capsys)
    assert code == 1
    assert [problem.name for problem in report.problems] == ["not_a_record"]
    assert not root.exists()


def test_a_record_carrying_a_tokens_key_is_told_the_writer_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a record carrying the one key a record used to have was refused as an unnamed extra key; that key is named, and any other extra key stays unnamed."""

    lines = fresh()
    lines[0]["other"] = 1
    lines[3]["tokens"] = 15

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert [(problem.line, problem.detail) for problem in report.problems] == [
        (1, f"{place_among(lines[0], 'other')}: Extra inputs are not permitted"),
        (4, "tokens is no longer a record's field: the writer counts"),
    ]
    assert all("other" not in line for line in err)


@pytest.mark.parametrize("name", list(CONTROLS))
def test_a_source_id_with_a_control_character_is_refused_and_named_on_one_line(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a source id with a newline in it made one problem span two stderr lines; the contract's one pattern refuses a control character, and the sniffed id is not repeated."""

    character = CONTROLS[name]
    lines = fresh()
    lines[3]["source_id"] = f"chat{character}0001"

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert named(report) == [(4, CHAT, None, "not_a_record")]
    assert [problem.detail for problem in report.problems] == [
        f"source_id: String should match pattern '{SOURCE_ID}'",
    ]
    assert len(err) == 2
    assert all(character not in line for line in err)


@pytest.mark.parametrize(
    ("source_id", "reason"),
    [
        ("/example/run-0001", SourceIdReason.ABSOLUTE),
        ("\\\\example\\run-0001", SourceIdReason.ABSOLUTE),
        ("C:\\example\\run-0001", SourceIdReason.ABSOLUTE),
        ("../run-0001", SourceIdReason.PARENT_STEP),
        ("runs/../run-0001", SourceIdReason.PARENT_STEP),
        ("runs\\..\\run-0001", SourceIdReason.PARENT_STEP),
        ("Z:../run-0001", SourceIdReason.PARENT_STEP),
        ("C:..\\run-0001", SourceIdReason.PARENT_STEP),
        (" /example/run-0001", SourceIdReason.LEADING_BLANK),
        (" ../run-0001", SourceIdReason.LEADING_BLANK),
    ],
    ids=[
        "a POSIX absolute path",
        "a UNC path",
        "a drive path",
        "a leading .. step",
        "a .. step inside",
        "a .. step behind backslashes",
        "a .. step behind a drive prefix",
        "a .. step behind a drive prefix and a backslash",
        "an absolute path behind a space",
        "a .. step behind a space",
    ],
)
def test_a_source_id_that_is_a_machines_path_is_refused_by_the_rules_sentence_and_never_repeated(
    source_id: str,
    reason: SourceIdReason,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: an absolute path passed the source id's pattern and entered a report's hashes key and a refused record's problem as its id, where a line names an id by the dataset's own form.

    The contract refuses it by the rule's own sentence, the sniffed id is not repeated, and the
    path is in neither the report nor stderr.
    """

    lines = fresh()
    lines[3]["source_id"] = source_id

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert named(report) == [(4, CHAT, None, "not_a_record")]
    assert [problem.detail for problem in report.problems] == [f"source_id: {reason}"]
    assert json.dumps(source_id)[1:-1] not in report.model_dump_json()
    assert all(source_id not in line for line in err)
    assert len(err) == 2


@pytest.mark.parametrize(
    "source_id",
    ["runs/example.v2/0001", "a:1", "C:x", "C:", "a:", "x..y", "task 7", "./run-0001"],
)
def test_a_relative_source_id_with_steps_dots_or_a_colon_stays_the_datasets_own_form(
    source_id: str,
) -> None:
    """The rule refuses a machine's path alone: a dataset-relative id with steps, dots inside a step, a letter and a colon with a name or nothing after it, a space inside or a leading . step is admitted as given."""

    record = BuildRecord.model_validate({**fresh()[3], "source_id": source_id})

    assert record.source_id == source_id


@pytest.mark.parametrize(
    "gap",
    [
        "a dump that is no YAML",
        "a mutated stored source name",
    ],
)
def test_a_broken_dumper_is_a_problem_naming_the_field_never_an_error_or_a_stored_key(
    gap: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a dump that was no YAML escaped write as an error, and a difference under a stored source name of the selection named the stored name; each is a problem naming the top-level field."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    declared = root / "tier.yaml"
    document = yaml.safe_load(declared.read_bytes())
    # A selection keys its shares by source name: a stored name no problem may carry.
    document["selection"] = SELECTION
    declared.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    before = files_of(root)
    real = yaml.dump
    mutate = {
        "a dump that is no YAML": lambda text: text + "unclosed: [\n",
        "a mutated stored source name": lambda text: text.replace(
            "example-swe", "example-xyz"
        ),
    }[gap]

    def broken(document: object, **options: object) -> str:
        return mutate(real(document, **options))

    monkeypatch.setattr(documents_module.yaml, "dump", broken)

    code, _, err, report = build(tmp_path, SECOND, capsys)

    assert code == 1
    assert [(problem.name, problem.detail) for problem in report.problems] == {
        "a dump that is no YAML": [
            ("yaml_unwritable", "the tier file does not read back as YAML"),
        ],
        "a mutated stored source name": [
            (
                "yaml_unwritable",
                f"the tier file's text at {place_among(TierFile.model_fields, 'selection', 'field')} does not survive the YAML round trip",
            )
        ],
    }[gap]
    assert "profile-one" not in report.model_dump_json()
    assert all("profile-one" not in line and "root build:" not in line for line in err)
    assert files_of(root) == before


@pytest.mark.parametrize("name", sorted(FIGURES))
def test_every_figure_the_messages_determine_is_held_on_a_stored_row(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a stored row edited in one derived figure taking its session back when the session is resubmitted.

    The four figures the row's own contract derives from its messages are refused at the read by
    place and kind, and the three the record is held to are disagreements by field, a boolean named
    without its value.

    The derived fields are the row's beyond its identity, its survey facts and its messages, so a
    field the row gains and this list lacks fails here.
    """

    assert set(DERIVED) == set(SessionRow.model_fields) - {
        "source",
        "session_sha256",
        "source_id",
        "raw_session_sha256",
        "repo_sha256",
        "session_model",
        "domain",
        "task_kind",
        "language",
        "messages",
    }
    assert set(DERIVED) == set(FIGURES)
    edit, said = FIGURES[name]
    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    rewritten(root, AGENT, "run-0002", **{name: edit})
    before = files_of(root)
    report_file = tmp_path / "second-report.json"
    records = input_file(tmp_path, [RECORDS[1]])

    code, out, err = run(
        ["build", str(root), "--from", str(records), "--report", str(report_file)],
        capsys,
    )

    assert (code, out) == (1, [])
    if name in HELD_BY_THE_ROW:
        assert err == [
            f"root build: sources/{AGENT}/sessions.parquet: row 2: {said}: run root check"
        ]
        assert not report_file.exists()
    else:
        report = BuildReport.model_validate_json(report_file.read_bytes())
        assert named(report) == [(1, AGENT, "run-0002", "index_disagrees")]
        assert report.problems[0].detail == said
        assert_no_text(report, err)
    assert files_of(root) == before


def test_a_newline_in_a_records_field_reaches_no_detail_so_each_problem_is_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a newline in the records' tokenizer once split one problem over two or three stderr lines, which the line writer then escaped.

    The tokenizer is a member of a closed set, refused by place, so no detail carries the newline
    and each problem is one line as written.
    """

    lines = fresh()
    for record in lines:
        record["tier"]["tokenizer"] = "o200k\nbase"

    first = (1, AGENT, "run-0001", "not_a_record")

    code, _, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert code == 1
    assert named(report)[0] == first
    assert all("\n" not in problem.detail for problem in report.problems)
    assert len(err) == len(report.problems) + 1


def test_a_refused_records_source_id_is_the_reports_alone_and_never_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the stderr line named a refused record by its source and source id, the upstream row's own text, where the report the data thread asked for is the key's home.

    A sentence planted as the source id reaches no stderr line, which names the record by its
    number and its source alone, and the report keeps the key.
    """

    lines = fresh()
    lines[0]["source_id"] = PLANTED
    del lines[0]["session_model"]
    root = tmp_path / "data" / "public"

    code, out, err, report = build(tmp_path, input_file(tmp_path, lines), capsys)

    assert (code, out) == (1, [])
    assert err == [
        "line 1: not_a_record: session_model: is missing, the source is agentic",
        f"1 problem(s), nothing written under {root}",
    ]
    assert named(report) == [(1, AGENT, PLANTED, "not_a_record")]


@pytest.mark.parametrize(
    ("folder", "lines"),
    [
        (
            "other\nsource",
            [
                f"root build: source name 1 of 1 is named outside {SOURCE_NAME}: run root check"
            ],
        ),
        (
            "other-source",
            [
                "line 1: session_elsewhere: its session is under another source's folder",
                "1 problem(s), nothing written under {root}",
            ],
        ),
    ],
    ids=["a folder named with a newline", "an ordinary folder name"],
)
def test_a_name_found_on_disk_reaches_a_line_only_under_its_rule(
    folder: str, lines: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a source folder's name reached a problem's detail from the listing without the contract, so a newline in it split one problem over three stderr lines once the line writer's escape went.

    A source folder named outside the rule root check holds it to is refused by its place before
    any table is read or any detail carries it, on one line; under an ordinary name the rows are
    read and the placement problem names its kind alone, never the folder's name.
    """

    data = tmp_path / "data"
    root = data / "public"
    plant_tier_file(root)
    if "\n" in folder:
        plant(data, {f"public/sources/{folder}/sessions.parquet": b""})
    else:
        plant_sessions(
            root,
            folder,
            [
                row_for(
                    {**RECORDS[0], "source": {**RECORDS[0]["source"], "name": folder}}
                )
            ],
        )
    before = files_of(root)

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [line.replace("{root}", str(root)) for line in lines],
    )
    assert files_of(root) == before


def test_the_record_schema_carries_the_source_id_rule() -> None:
    """What would drift silently: the source id's control-character ban sat in a validator the record's JSON Schema does not carry; it is the field's one pattern, read back here."""

    record = BuildRecord.model_json_schema()
    patterns = {"record": record["properties"]["source_id"]["pattern"]}

    assert patterns == {"record": SOURCE_ID}
    rule = re.compile(patterns["record"])
    assert rule.fullmatch("run-0001") is not None
    assert rule.fullmatch("   ") is None
    assert rule.fullmatch("run-0001\n") is None
    assert [
        name
        for name, character in CONTROLS.items()
        if rule.fullmatch(f"run{character}0001")
    ] == []


@pytest.mark.parametrize(
    "report",
    [
        "data/public/sources/example-agent/../../../report.json",
        "data/public/../report.json",
    ],
)
def test_a_report_path_resolving_outside_the_tier_makes_no_folder_under_it(
    report: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a --report path with '..' was guarded on its resolved form, outside the tier, and made on its literal one, so a refused run on a missing tier left an empty source folder the next build refused as source_missing."""

    records = input_file(tmp_path, ["{"])
    root = tmp_path / "data" / "public"
    root.parent.mkdir()
    written = tmp_path / "data" / "report.json"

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

    assert (code, out) == (1, [])
    assert err == [
        "line 1: not_a_record: json_invalid",
        f"1 problem(s), nothing written under {root}",
    ]
    assert not root.exists()
    assert named(BuildReport.model_validate_json(written.read_bytes())) == [
        (1, None, None, "not_a_record")
    ]
    code, _, err, _ = build(tmp_path, FIRST, capsys)
    assert (code, err) == (0, [])


@pytest.mark.parametrize(
    ("relative", "content", "said"),
    [
        (
            f"public/sources/{AGENT}/source.yaml",
            b'setting: agentic\nfamily: cli\nsource_url: "\\U00110000"\nlicense: CC-BY-4.0\n',
            f"sources/{AGENT}/source.yaml: YAML: StrictLoaderError at line 3, column 16",
        ),
        (
            "public/tier.yaml",
            b'seed: 7\ntokenizer: "\\U00110000"\n',
            "tier.yaml: YAML: StrictLoaderError at line 2, column 15",
        ),
        (
            "public/tier.yaml",
            b"seed: 1" + b":00" * 1200 + b"\ntokenizer: o200k_base\n",
            "tier.yaml: YAML: ConstructorError at line 1, column 7",
        ),
    ],
    ids=[
        "a source.yaml",
        "a tier.yaml",
        "a tier.yaml with a context mark alone",
    ],
)
def test_a_stored_file_the_scanner_cannot_read_is_refused_by_kind_and_mark(
    relative: str,
    content: bytes,
    said: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a quoted escape past the code space raised a bare ValueError from the scanner through the stored-file readers and ended the writer with a traceback.

    The loader turns it into its own refusal at the reader's mark, so the file is refused by kind, line and
    column, nothing quoted, and nothing written. A sexagesimal int of over a thousand places is PyYAML's
    ConstructorError with a context mark alone, which the stored path reads as the loader does.
    """

    data = tmp_path / "data"
    plant(data, {relative: content})
    before = files_of(data)

    code, out, err = run(["build", str(data / "public"), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (1, [], [f"root build: {said}"])
    assert files_of(data) == before


@pytest.mark.parametrize(
    ("relative", "content", "said"),
    [
        (
            "public/tier.yaml",
            EXAMPLE_TIER.replace(
                b"  scorers:\n    - decider-model\n", b"  scorers: false\n"
            ),
            "tier.yaml: drafting: list_type",
        ),
        (
            "public/tier.yaml",
            EXAMPLE_TIER.replace(
                b"  embedder: embedder-model\n", b"  embedder: null\n"
            ),
            "tier.yaml: drafting: string_type",
        ),
        (
            "public/tier.yaml",
            EXAMPLE_TIER.replace(
                b"tool_output_truncation:\n  name: head_tail\n  version: 2\n  threshold: 40000\n  head: 20000\n  tail: 20000\n",
                b"tool_output_truncation: null\n",
            ),
            "tier.yaml: tool_output_truncation: model_type",
        ),
    ],
    ids=[
        "a drafting whose scorers are a boolean",
        "a drafting whose embedder is null",
        "a tier.yaml whose truncation is null",
    ],
)
def test_a_stored_file_outside_its_contract_is_refused_by_place_and_kind(
    relative: str,
    content: bytes,
    said: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a list field given as a boolean or null raised a bare TypeError from the contract's list check through the tier file's reader and ended the writer with a traceback.

    The contract's guard makes it one validation problem, refused by place and kind, nothing
    written.
    """

    data = tmp_path / "data"
    plant(data, {relative: content})
    before = files_of(data)

    code, out, err = run(["build", str(data / "public"), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (1, [], [f"root build: {said}"])
    assert files_of(data) == before


# A sentinel planted in a stored YAML file where pydantic's location or message would carry it, and the line the build says instead.
STORED_LEAKS: dict[str, tuple[str, bytes, str]] = {
    "an invalid pillar in source.yaml": (
        f"sources/{AGENT}/source.yaml",
        f"pillar: {SENTINEL}\nfamily: cli\nsource_url: https://example.com/sessions\nlicense: CC-BY-4.0\ntier: public\n".encode(),
        f"root build: sources/{AGENT}/source.yaml: union_tag_invalid",
    ),
}


@pytest.mark.parametrize("name", list(STORED_LEAKS))
def test_a_refused_stored_file_leaks_nothing_of_itself_into_the_line(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a stored file's refusal worded from pydantic's location and message, which carry a stored value in a discriminator tag or a dict key; the build's readers name the file, the place and the kind alone, nothing written."""

    build(tmp_path, FIRST, capsys)
    root = tmp_path / "data" / "public"
    relative, content, said = STORED_LEAKS[name]
    (root / relative).write_bytes(content)
    before = files_of(root)

    code, out, err = run(["build", str(root), "--from", str(SECOND)], capsys)

    assert (code, out, err) == (1, [], [said])
    assert SENTINEL.lower() not in err[0].lower()
    assert files_of(root) == before


def test_a_report_under_a_link_to_a_file_is_said_by_the_flag_and_the_kind_never_the_links_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A --report under a link at a file: the report's folder cannot be made after the build, and the line once named the link's target through the OS error's path. The line is the flag and the kind alone, exit 1 with the tier as written."""

    records = input_file(tmp_path, fresh())
    root = tmp_path / "data" / "public"
    root.parent.mkdir()
    taken = tmp_path / "planted-target.jsonl"
    taken.write_bytes(b"")
    link = tmp_path / "report-folder"
    link.symlink_to(taken.name)

    code, out, err = run(
        [
            "build",
            str(root),
            "--from",
            str(records),
            "--report",
            str(link / "report.json"),
        ],
        capsys,
    )

    assert (code, out, err) == (1, [], ["root build: --report: File exists"])
    assert set(files_of(root)) == written_files((AGENT, CHAT), with_tasks=(AGENT,))

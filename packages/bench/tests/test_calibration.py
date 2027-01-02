"""thirdviewbench audit report over the hand-written records and units under tests/data/calibration, the units file's own refusals, and the report's refusal of a unit off the route's offer."""

import json
import os
import re
import shutil
from hashlib import sha256
from pathlib import Path

import pytest
from helpers.audit import PLANTED as WORKER_WORDS
from helpers.audit import QUESTIONS, QUESTIONS_FILE, carrying
from helpers.contracts import place_among

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.calibration import Rates, Report
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.call.questions import names_of
from thirdviewbench.data.audit.report import table_of
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.workers import PACKAGE

# The tests' set's names, which the table prints a stored question or class by.
NAMES = names_of(QUESTIONS.texts)

DATA = PACKAGE / "tests" / "data" / "calibration"
RECORDS = DATA / "records.jsonl"
UNITS = DATA / "units.jsonl"
EXPECTED_TABLE = (DATA / "report.txt").read_text(encoding="utf-8")
EXPECTED_JSON = (DATA / "report.json").read_text(encoding="utf-8")

# One rate at a threshold nothing reaches, as the report writes it, which each refusal case below changes in one place.
UNREACHED = {
    "threshold": 0.9,
    "true_positives": 0,
    "false_positives": 0,
    "false_negatives": 2,
    "true_negatives": 1,
    "recall": 0.0,
    "precision": None,
    "f1": None,
}

# The first record's session id and uuid, which the records the report refuses below name.
FIRST_RECORD = (
    "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    "0a0a0001-0000-4000-8000-000000000001",
)

# One unit line the contract accepts, naming the first record, which each refusal case below changes in one place.
UNIT = {
    "session": FIRST_RECORD[0],
    "uuid": FIRST_RECORD[1],
    "label": "positive",
    "leaves": ["too_long"],
}

# A sentence of a unit's own that no refusal and no report may print: as a session id, a uuid, a key or a class.
PLANTED = "could this reader take the answer from the first screen"


def beside(records: Path) -> Path:
    """The records file with the data's run record copied beside it, as the audit leaves them."""

    shutil.copyfile(DATA / "counts.json", records.with_name("counts.json"))

    return records


def reported(argv: list[str]) -> None:
    """One run of the report command."""

    args = build_parser().parse_args(
        ["audit", "report", "--questions", str(QUESTIONS_FILE), *argv]
    )
    args.run(args)


def test_the_report_over_the_hand_written_records_is_the_table_computed_by_hand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The table on stdout and the JSON at --out are the hand-computed report over seven units and seven records, and the table renders again from the JSON alone.

    The data holds each control once: a unit whose find call is refused, a threshold nothing
    reaches, a question with no positive, a false alarm alone above a threshold, one question
    version under two tokenizers, the second block holding a record the file does not list
    too, and a unit with no record. A folder missing under --out is made, and without --out the
    JSON lands beside the records.
    """

    out = tmp_path / "made" / "report.json"

    reported([str(RECORDS), "--units", str(UNITS), "--out", str(out)])

    report = Report.model_validate_json(EXPECTED_JSON)
    assert capsys.readouterr().out == EXPECTED_TABLE
    assert out.read_text(encoding="utf-8") == EXPECTED_JSON
    assert report.sets[0].units_sha256 == sha256(UNITS.read_bytes()).hexdigest()
    assert table_of(report, NAMES) == EXPECTED_TABLE

    copy = tmp_path / "beside" / "records.jsonl"
    copy.parent.mkdir()
    copy.write_bytes(RECORDS.read_bytes())
    reported([str(beside(copy)), "--units", str(UNITS)])

    assert copy.with_name("report.json").read_text(encoding="utf-8") == EXPECTED_JSON


def test_two_records_apart_in_their_reader_rule_alone_are_two_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reader rule changes what a turn is, so records under two rules are never merged: the first record moved under another rule is a block of its own, and its old block counts one less.

    The table and the JSON name the rule beside the questions file and the tokenizer.
    """

    lines = RECORDS.read_text(encoding="utf-8").split("\n")
    written = f'"reader_rule": "{json.loads(lines[0])["reader_rule"]}"'
    assert lines[0].count(written) == 1
    lines[0] = lines[0].replace(written, '"reader_rule": "2000-01-01.1"')
    records = beside(tmp_path / "records.jsonl")
    records.write_text("\n".join(lines), encoding="utf-8")
    out = tmp_path / "report.json"

    reported([str(records), "--units", str(UNITS), "--out", str(out)])

    head, *rest = Report.model_validate_json(EXPECTED_JSON).versions
    report = Report.model_validate_json(out.read_text(encoding="utf-8"))
    assert [
        (version.tokenizer, version.reader_rule, version.recorded)
        for version in report.versions
    ] == [
        (head.tokenizer, "2000-01-01.1", 1),
        (head.tokenizer, head.reader_rule, head.recorded - 1),
        *(
            (version.tokenizer, version.reader_rule, version.recorded)
            for version in rest
        ),
    ]
    texts = head.question_texts
    assert (
        f"questions file 1 of the report, sha256 "
        f"{head.questions_sha256}, prompts file sha256 {head.prompts_sha256}, "
        f"tokenizer {head.tokenizer}, "
        f"reader rule earlier, recorded 1, question texts {texts.find} characters\n"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("beside tracked records", "where git would track it"),
        ("a tracked place", "where git would track it"),
        ("a tracked file in an ignored folder", "where git would track it"),
        ("a dot-dot into the checkout", "named as a folder, not a file"),
        ("a trailing slash", "named as a folder, not a file"),
        ("a trailing dot", "named as a folder, not a file"),
        ("an empty name", "named as a folder, not a file"),
        ("a folder", "a folder, not a file"),
        ("the records", "names an input of the report"),
        ("the units", "names an input of the report"),
        ("the run record beside the records", "names an input of the report"),
        ("a link to the records", "names an input of the report"),
        ("a link to a tracked file", "where git would track it"),
        ("a default link to the units", "names an input of the report"),
        ("the questions file", "names an input of the report"),
        ("a link to the questions file", "names an input of the report"),
        ("a hard link to the questions file", "names an input of the report"),
        ("a hard link to the records", "names an input of the report"),
    ],
    ids=lambda value: str(value).replace(" ", "-")[:40],
)
def test_the_report_refuses_an_out_git_would_track_a_folder_a_link_or_an_input(
    case: str,
    reason: str,
    checkout: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The report names session ids and turn uuids, measured data that must never land where git tracks it, a folder cannot take the file, and an --out at an input would replace the records or the labels with the report.

    A raw name ending in a separator or a dot is refused before resolving would drop it, the whole
    path is resolved before any check, so neither a dot-dot nor a link at the file's name, named or
    the default report.json beside the records, slips past the audit's --out guard or the input
    check, and the file itself is asked of git, since .vscode/* with !.vscode/settings.json
    ignores the folder and tracks the file. An input is refused before anything is read or
    written. Every place a failed refusal would write sits under the test's own folders.
    """

    records = tmp_path / "records.jsonl"
    units = tmp_path / "units.jsonl"
    records.write_bytes(RECORDS.read_bytes())
    units.write_bytes(UNITS.read_bytes())
    shutil.copyfile(DATA / "counts.json", tmp_path / "counts.json")
    tracked = checkout / "notes.txt"
    tracked.write_text("kept\n", encoding="utf-8")
    beside = checkout / "tests" / "records.jsonl"
    beside.parent.mkdir()
    beside.write_bytes(RECORDS.read_bytes())
    (tmp_path / "to-records.json").symlink_to(records)
    (tmp_path / "to-tracked.json").symlink_to(tracked)
    linked = tmp_path / "linked" / "records.jsonl"
    linked.parent.mkdir()
    linked.write_bytes(RECORDS.read_bytes())
    linked.with_name("report.json").symlink_to(units)
    questions = tmp_path / "questions.yaml"
    questions.write_bytes(QUESTIONS_FILE.read_bytes())
    (tmp_path / "to-questions.json").symlink_to(questions)
    os.link(questions, tmp_path / "same-questions.json")
    os.link(records, tmp_path / "same-records.json")
    own = [str(records), "--units", str(units), "--out"]
    argvs = {
        "beside tracked records": [str(beside), "--units", str(units)],
        "a tracked place": [*own, str(checkout / "src" / "report.json")],
        "a tracked file in an ignored folder": [
            *own,
            str(checkout / ".vscode" / "settings.json"),
        ],
        "a dot-dot into the checkout": [*own, str(checkout / "work" / "..")],
        "a trailing slash": [*own, f"{tmp_path / 'missing'}/"],
        "a trailing dot": [*own, f"{tmp_path / 'missing'}/."],
        "an empty name": [*own, ""],
        "a folder": [*own, str(tmp_path)],
        "the records": [*own, str(records)],
        "the units": [*own, str(units)],
        "the run record beside the records": [*own, str(tmp_path / "counts.json")],
        "a link to the records": [*own, str(tmp_path / "to-records.json")],
        "a link to a tracked file": [*own, str(tmp_path / "to-tracked.json")],
        "a default link to the units": [str(linked), "--units", str(units)],
        "the questions file": [
            "--questions",
            str(questions),
            *own,
            str(questions),
        ],
        "a link to the questions file": [
            "--questions",
            str(questions),
            *own,
            str(tmp_path / "to-questions.json"),
        ],
        "a hard link to the questions file": [
            "--questions",
            str(questions),
            *own,
            str(tmp_path / "same-questions.json"),
        ],
        "a hard link to the records": [*own, str(tmp_path / "same-records.json")],
    }

    with pytest.raises(SystemExit) as refusal:
        reported(argvs[case])

    assert (refusal.value.code, reason in capsys.readouterr().err) == (2, True)
    assert (records.read_bytes(), units.read_bytes()) == (
        RECORDS.read_bytes(),
        UNITS.read_bytes(),
    )
    assert (tmp_path / "counts.json").read_bytes() == (
        DATA / "counts.json"
    ).read_bytes()
    assert questions.read_bytes() == QUESTIONS_FILE.read_bytes()
    assert tracked.read_text(encoding="utf-8") == "kept\n"
    assert not (tmp_path / "missing").exists()
    assert not any(
        path.exists()
        for path in (
            checkout / "src" / "report.json",
            checkout / "tests" / "report.json",
            checkout / ".vscode" / "settings.json",
        )
    )


def test_an_out_at_a_malformed_questions_file_is_the_collision_refusal_before_any_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The questions file is read after the output is checked against every input: a malformed file named by --questions and by --out is refused as the collision, never by the loader, and its bytes stand.

    The same file under a fresh --out is the loader's refusal, the control.
    """

    records = tmp_path / "records.jsonl"
    units = tmp_path / "units.jsonl"
    records.write_bytes(RECORDS.read_bytes())
    units.write_bytes(UNITS.read_bytes())
    shutil.copyfile(DATA / "counts.json", tmp_path / "counts.json")
    malformed = tmp_path / "set.yaml"
    malformed.write_text("find: [\n", encoding="utf-8")
    argv = ["--questions", str(malformed), str(records), "--units", str(units), "--out"]

    with pytest.raises(SystemExit) as collision:
        reported([*argv, str(malformed)])
    collided = capsys.readouterr().err
    with pytest.raises(SystemExit) as loader:
        reported([*argv, str(tmp_path / "report.json")])
    refused = capsys.readouterr().err

    assert (collision.value.code, loader.value.code) == (2, 2)
    assert "--out: names an input of the report" in collided
    assert "YAML" not in collided
    assert "--questions: set.yaml: YAML: " in refused
    assert malformed.read_text(encoding="utf-8") == "find: [\n"
    assert not (tmp_path / "report.json").exists()


def test_an_out_at_an_input_is_refused_before_either_input_is_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With --out at an input, a units file read first would be reported for its own faults and a records file read for nothing before the refusal: both inputs here are no JSON, and the output's refusal is the one said, both untouched."""

    records = tmp_path / "records.jsonl"
    units = tmp_path / "units.jsonl"
    records.write_text("not a record\n", encoding="utf-8")
    units.write_text("not a unit\n", encoding="utf-8")

    with pytest.raises(SystemExit) as refusal:
        reported([str(records), "--units", str(units), "--out", str(units)])

    assert (
        refusal.value.code,
        "names an input of the report" in capsys.readouterr().err,
    ) == (2, True)
    assert (records.read_text(encoding="utf-8"), units.read_text(encoding="utf-8")) == (
        "not a record\n",
        "not a unit\n",
    )


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        (
            [{**UNIT, "leaves": []}],
            ":1: a positive unit names at least one leaf, a negative none",
        ),
        (
            [{**UNIT, "label": "negative"}],
            ":1: a positive unit names at least one leaf, a negative none",
        ),
        (
            [{**UNIT, "leaves": ["too_long", "too_long"]}],
            ":1: leaves.1: names a leaf again",
        ),
        ([{**UNIT, "label": "maybe"}], ":1: label: Input should be 'positive' or"),
        (
            [{**UNIT, "choices": {"object": 3}}],
            ":1: choices key 1 of 1: Input should be",
        ),
        (
            [{**UNIT, "note": "x"}],
            f":1: {place_among(UNIT, 'note')}: Extra inputs are not permitted",
        ),
        (
            [UNIT, {**UNIT, "label": "negative", "leaves": []}],
            ":2: lists a unit a second time",
        ),
        (
            [{**UNIT, "session": PLANTED}],
            ":1: session: is no uuid in its lowercase text form",
        ),
        (
            [{**UNIT, "uuid": PLANTED}],
            ":1: uuid: is no uuid in its lowercase text form",
        ),
        (b"\xff\n", ":1: json_invalid"),
        (
            b'{"session": "s", "uuid": "u", "label": "positive", "leaves": ["too_long"], "tokens": '
            + b"1" * 4500
            + b"}\n",
            ":1: json_invalid",
        ),
        (
            b'\xef\xbb\xbf{"session": "s", "uuid": "u", "label": "positive", "leaves": ["too_long"]}\n',
            ":1: json_invalid",
        ),
        (
            '{"session": "s", "uuid": "u", "label": "positive", "leaves": ["too_long"]}\n'.encode(
                "utf-16"
            ),
            ":1: json_invalid",
        ),
        (
            b'{"session": "s", "uuid": "u", "label": "positive", "leaves": ["\\ud800"]}\n',
            ":1: json_invalid",
        ),
        (
            (
                b'{"session": "s", "uuid": "u", "label": "positive", "leaves": ["too_long"], '
                b'"could this reader take the answer from the first screen": "\\ud800"}\n'
            ),
            ":1: json_invalid",
        ),
    ],
    ids=[
        "a positive with no leaves",
        "a negative with a leaf",
        "a leaf twice",
        "a label outside the two",
        "a class that is no string",
        "a key outside the shape",
        "a unit listed twice",
        "a sentence as the session id",
        "a sentence as the uuid",
        "a line of a byte that is no UTF-8",
        "a number of 4,500 digits",
        "a line behind a byte order mark",
        "a file in UTF-16",
        "a lone surrogate escape in a leaf",
        "a planted key beside a lone surrogate",
    ],
)
def test_a_units_file_outside_the_contract_is_refused_by_line(
    lines: list[dict[str, object]] | bytes, reason: str, tmp_path: Path
) -> None:
    """A unit outside the contract would count where it should not, and each is refused by its line before any call or count, a line of other bytes than UTF-8 as no JSON at its line.

    A positive with no leaves reaches no leaf's recall, a negative with leaves reaches one, and a
    unit listed twice counts twice. The ids are UUIDs as the records spell them, so a sentence in
    either slot is refused by place and never printed as an id. The names, the leaves and the
    classes, are the question set's, which the audit's dry run holds them to.
    """

    path = tmp_path / "units.jsonl"
    if isinstance(lines, bytes):
        path.write_bytes(lines)
    else:
        path.write_text(
            "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
        )

    with pytest.raises(ValueError, match=re.escape(f"{path.name}{reason}")) as refusal:
        read_units(path)

    assert PLANTED not in str(refusal.value)


@pytest.mark.parametrize(
    ("choices", "reason"),
    [
        (
            {"object": "unoffered", "fixed_after": "yes"},
            "choices key 1 of 2: names a class its question never offers",
        ),
        (
            {"object": "reply", "fix_ai": "none"},
            "choices key 2 of 2: names the block question, its classes numbered per turn, which no unit can label",
        ),
    ],
    ids=["a class the route never offered", "a label on the fix question"],
)
def test_the_report_refuses_a_unit_off_the_routes_offer_by_place_as_the_dry_run_does(
    choices: dict[str, str],
    reason: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A class the route never offered once printed in the table and in report.json as the file spelled it, where the dry run refuses the unit by place.

    The report refuses it through the same check, names the key's place and nothing of the
    class, and writes no report; the file as committed passes above.
    """

    lines = UNITS.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["choices"] = choices
    units = tmp_path / "units.jsonl"
    units.write_text(
        "\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8"
    )
    out = tmp_path / "report.json"

    with pytest.raises(SystemExit) as refusal:
        reported([str(RECORDS), "--units", str(units), "--out", str(out)])

    assert str(refusal.value) == (
        f"audit report: unit {FIRST_RECORD[0]} {FIRST_RECORD[1]}: {reason}"
    )
    captured = capsys.readouterr()
    assert PLANTED not in str(refusal.value) + captured.out + captured.err
    assert not out.exists()


def test_a_run_record_outside_its_contract_is_refused_by_place_never_by_its_text(
    tmp_path: Path,
) -> None:
    """A counts.json whose field held a sentence once reached the refusal whole, in pydantic's message with the input's value; the run record is read through the shared renderer, so the refusal names the file, the place and the kind alone."""

    records = tmp_path / "records.jsonl"
    records.write_bytes(RECORDS.read_bytes())
    counts = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
    counts["run"]["parallel"] = PLANTED
    records.with_name("counts.json").write_text(json.dumps(counts), encoding="utf-8")

    with pytest.raises(SystemExit) as refusal:
        reported(
            [str(records), "--units", str(UNITS), "--out", str(tmp_path / "out.json")]
        )

    assert str(refusal.value) == (
        "audit report: counts.json: run.parallel: "
        "Input should be a valid integer, unable to parse string as an integer"
    )
    assert PLANTED not in str(refusal.value)


def test_the_report_refuses_an_older_counts_file_by_its_place_and_kind_never_by_its_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A counts.json written before the failed turn's and the refused log's records named the worker's exit code carries the worker's words in both, and the report printed them through pydantic's input_value.

    The report refuses it by the file, the place and the kind alone, exit 1, nothing written and
    nothing of the words on stderr; the same file in the records' shape is taken, the report as
    expected.
    """

    records = tmp_path / "records.jsonl"
    records.write_bytes(RECORDS.read_bytes())
    counts = records.with_name("counts.json")
    document = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
    failed = {
        "session_id": FIRST_RECORD[0],
        "path": "one.jsonl",
        "turn_index": 1,
        "uuid": FIRST_RECORD[1],
        "attempts": 0,
        "voided": [],
    }
    worker = {"kind": "worker", "failure": "death", "run": 1}
    out = tmp_path / "report.json"

    older = {**worker, "error": f"classify.mts exited 3: {WORKER_WORDS}"}
    document["run"]["failed"] = [{**failed, "failures": [older]}]
    document["run"]["refused"] = [
        {"path": "two.jsonl", "under": 1, "error": WORKER_WORDS}
    ]
    counts.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SystemExit) as refusal:
        reported([str(records), "--units", str(UNITS), "--out", str(out)])

    # pydantic's message cuts a long input short, so the sentence's head is looked for as well as the whole.
    said = f"{refusal.value}\n{capsys.readouterr().err}"
    assert (WORKER_WORDS in said, WORKER_WORDS[:20] in said, out.exists()) == (
        False,
        False,
        False,
    )
    assert carrying(tmp_path, WORKER_WORDS) == ["counts.json"]
    assert str(refusal.value) == (
        "audit report: counts.json: run.failed.0.failures.0.worker.exit_code: "
        "Field required"
    )

    document["run"]["failed"] = [{**failed, "failures": [{**worker, "exit_code": 3}]}]
    document["run"]["refused"] = [{"log": 1, "under": 1, "exit_code": 1}]
    counts.write_text(json.dumps(document), encoding="utf-8")

    reported([str(records), "--units", str(UNITS), "--out", str(out)])

    assert out.read_text(encoding="utf-8") == EXPECTED_JSON


@pytest.mark.parametrize(
    "changes",
    [{"precision": 0.0}, {"recall": None}, {"false_positives": 1}],
    ids=[
        "a precision of zero where nothing divides",
        "a recall undefined where something does",
        "a count that divides beside None",
    ],
)
def test_a_ratio_between_defined_and_undefined_is_refused(
    changes: dict[str, object],
) -> None:
    """A writer that put zero where nothing divides or None beside a count that does would land as a plausible number; the contract refuses it."""

    with pytest.raises(RefusalError):
        Rates.model_validate({**UNREACHED, **changes})


@pytest.mark.parametrize(
    "content",
    [
        UNITS.read_bytes().replace(b"\n", b"\r\n"),
        UNITS.read_bytes().replace(b"\n", b"\n \t\n", 1),
        UNITS.read_bytes() + b"\n",
    ],
    ids=["CRLF endings", "an interior blank line", "a second trailing newline"],
)
def test_the_units_file_reads_the_same_units_under_crlf_a_blank_line_or_a_trailing_newline(
    content: bytes, tmp_path: Path
) -> None:
    """The rule the units, index and records readers share, at the units file: a CRLF ending, a line of JSON whitespace alone, space, tab or CR, and a trailing newline are no line's problem, and the units read are the committed file's."""

    path = tmp_path / "units.jsonl"
    path.write_bytes(content)

    assert read_units(path).units == read_units(UNITS).units


@pytest.mark.parametrize(
    ("content", "line"),
    [
        (UNITS.read_bytes().replace(b"\n", "\n\u00a0\n".encode(), 1), 2),
        (UNITS.read_bytes().replace(b"\n", b"\n\n\nnope\n", 1), 4),
    ],
    ids=[
        "a no-break space alone, no blank to the reader",
        "a line that is no JSON after two blank lines, counted",
    ],
)
def test_the_units_file_refuses_a_no_break_space_line_and_counts_a_blank_one(
    content: bytes, line: int, tmp_path: Path
) -> None:
    """The same rule's other half: a U+00A0 space is no JSON whitespace, so a line of one alone is no JSON at its number, where a reader stripping Unicode whitespace would skip it.

    A blank line uses up its number, so the line after it is named by its own.
    """

    path = tmp_path / "units.jsonl"
    path.write_bytes(content)

    with pytest.raises(
        ValueError, match=re.escape(f"{path.name}:{line}: json_invalid")
    ):
        read_units(path)

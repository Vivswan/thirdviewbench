"""thirdviewbench calibration report over the hand-written records and units under tests/data/calibration, and the units file's own refusals."""

import json
import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from thirdviewbench.audit.questions import LEAVES, RESTATED
from thirdviewbench.calibration.report import columns_of, table_of, version_lines
from thirdviewbench.calibration.units import read_units
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.calibration import Agreement, Leaf, Rates, Report
from thirdviewbench.workers import ROOT

DATA = ROOT / "tests" / "data" / "calibration"
RECORDS = DATA / "records.jsonl"
UNITS = DATA / "units.jsonl"
EXPECTED_TABLE = (DATA / "report.txt").read_text(encoding="utf-8")
EXPECTED_JSON = (DATA / "report.json").read_text(encoding="utf-8")

# One unit line the contract accepts, which each refusal case below changes in one place.
UNIT = {"session": "s", "uuid": "u", "label": "positive", "leaves": ["too_long"]}

# One rate at a threshold nothing reaches, as the report writes it, which each refusal case below changes in one place.
UNREACHED = {
    "threshold": 0.9,
    "true_positives": 0,
    "false_positives": 0,
    "false_negatives": 2,
    "true_negatives": 1,
    "recall": 0.0,
    "precision": None,
}

# One agreement over no compared unit, as the report writes it, which each refusal case below changes in one place.
UNCOMPARED = {
    "first": "find",
    "second": "second_view",
    "compared": 0,
    "rates": [{"threshold": 0.5, "agreed": 0, "rate": None}],
}

# The first record's session id and uuid, which the records the report refuses below name.
FIRST_RECORD = (
    "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    "0a0a0001-0000-4000-8000-000000000001",
)


def reported(argv: list[str]) -> None:
    """One run of the report command."""

    args = build_parser().parse_args(["calibration", "report", *argv])
    args.run(args)


def test_the_report_over_the_hand_written_records_is_the_table_computed_by_hand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The table on stdout and the JSON at --out are the hand-computed report over seven units and seven records, and the table renders again from the JSON alone.

    The data holds each control once: a unit whose find call is refused, a threshold nothing
    reaches, a question with no positive, a false alarm alone above a threshold, two question
    versions under two tokenizers with a third block from a record the file does not list, a
    version without a third view, and a unit with no record. A folder missing under --out is
    made, and without --out the JSON lands beside the records.
    """

    out = tmp_path / "made" / "report.json"

    reported([str(RECORDS), "--units", str(UNITS), "--out", str(out)])

    report = Report.model_validate_json(EXPECTED_JSON)
    assert capsys.readouterr().out == EXPECTED_TABLE
    assert out.read_text(encoding="utf-8") == EXPECTED_JSON
    assert report.units_sha256 == sha256(UNITS.read_bytes()).hexdigest()
    assert table_of(report) == EXPECTED_TABLE

    beside = tmp_path / "beside" / "records.jsonl"
    beside.parent.mkdir()
    beside.write_bytes(RECORDS.read_bytes())
    reported([str(beside), "--units", str(UNITS)])

    assert beside.with_name("report.json").read_text(encoding="utf-8") == EXPECTED_JSON


def test_a_version_whose_records_hold_one_view_ends_at_its_questions_table() -> None:
    """A records file from --views find has one view per record, so no pair to agree: its block ends at the questions table, with no empty pair header under it, where the same version with a second view gets the table."""

    report = Report.model_validate_json(EXPECTED_JSON)
    version = report.versions[1]
    find = next(view for view in version.views if view.view == "find")
    alone = version.model_copy(update={"views": [find], "agreement": []})
    columns = columns_of(report)

    paired = version_lines(version, report.thresholds, columns)
    lines = version_lines(alone, report.thresholds, columns)

    assert paired[-2].startswith("pair")
    assert lines == paired[: 3 + len(find.questions)]
    assert lines[-1].startswith("find ")


def test_two_records_apart_in_their_reader_rule_alone_are_two_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reader rule changes what a turn is, so records under two rules are never merged: the first record moved under another rule is a block of its own, and its old block counts one less.

    The table and the JSON name the rule beside the question version and the tokenizer.
    """

    lines = RECORDS.read_text(encoding="utf-8").split("\n")
    written = f'"reader_rule": "{json.loads(lines[0])["reader_rule"]}"'
    assert lines[0].count(written) == 1
    lines[0] = lines[0].replace(written, '"reader_rule": "2000-01-01.1"')
    records = tmp_path / "records.jsonl"
    records.write_text("\n".join(lines), encoding="utf-8")
    out = tmp_path / "report.json"

    reported([str(records), "--units", str(UNITS), "--out", str(out)])

    head, *rest = Report.model_validate_json(EXPECTED_JSON).versions
    report = Report.model_validate_json(out.read_text(encoding="utf-8"))
    assert [
        (
            version.question_version,
            version.tokenizer,
            version.reader_rule,
            version.recorded,
        )
        for version in report.versions
    ] == [
        (head.question_version, head.tokenizer, "2000-01-01.1", 1),
        (head.question_version, head.tokenizer, head.reader_rule, head.recorded - 1),
        *(
            (
                version.question_version,
                version.tokenizer,
                version.reader_rule,
                version.recorded,
            )
            for version in rest
        ),
    ]
    assert (
        f"question version {head.question_version}, tokenizer {head.tokenizer}, "
        "reader rule 2000-01-01.1, recorded 1\n"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("beside tracked records", "where git would track it"),
        ("a tracked place", "where git would track it"),
        ("a tracked file in an ignored folder", "where git would track it"),
        ("a dot-dot into the checkout", "names a folder, not a file"),
        ("a trailing slash", "names a folder, not a file"),
        ("a trailing dot", "names a folder, not a file"),
        ("an empty name", "names a folder, not a file"),
        ("a folder", "is a folder, not a file"),
        ("the records", "is an input of the report"),
        ("the units", "is an input of the report"),
        ("a link to the records", "is an input of the report"),
        ("a link to a tracked file", "where git would track it"),
        ("a default link to the units", "is an input of the report"),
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
        "a link to the records": [*own, str(tmp_path / "to-records.json")],
        "a link to a tracked file": [*own, str(tmp_path / "to-tracked.json")],
        "a default link to the units": [str(linked), "--units", str(units)],
    }

    with pytest.raises(SystemExit) as refusal:
        reported(argvs[case])

    assert (refusal.value.code, reason in capsys.readouterr().err) == (2, True)
    assert (records.read_bytes(), units.read_bytes()) == (
        RECORDS.read_bytes(),
        UNITS.read_bytes(),
    )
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
        "is an input of the report" in capsys.readouterr().err,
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
            ":1: Value error, a positive unit names at least one leaf, a negative none",
        ),
        (
            [{**UNIT, "label": "negative"}],
            ":1: Value error, a positive unit names at least one leaf, a negative none",
        ),
        (
            [{**UNIT, "leaves": ["too_long", "too_long"]}],
            ":1: Value error, leaves repeat too_long",
        ),
        (
            [{**UNIT, "leaves": ["pushback"]}],
            ":1: leaves.0: Input should be 'too_long'",
        ),
        ([{**UNIT, "label": "maybe"}], ":1: label: Input should be 'positive' or"),
        ([{**UNIT, "note": "x"}], ":1: note: Extra inputs are not permitted"),
        (
            [UNIT, {**UNIT, "label": "negative", "leaves": []}],
            ":2: unit s u is listed twice",
        ),
        (b"\xff\n", ": 'utf-8' codec can't decode byte 0xff"),
    ],
    ids=[
        "a positive with no leaves",
        "a negative with a leaf",
        "a leaf twice",
        "a leaf outside the known leaves",
        "a label outside the two",
        "a key outside the shape",
        "a unit listed twice",
        "a file that is not UTF-8",
    ],
)
def test_a_units_file_outside_the_contract_is_refused_by_line(
    lines: list[dict[str, object]] | bytes, reason: str, tmp_path: Path
) -> None:
    """A unit outside the contract would count where it should not, and each is refused by its line before any call or count, a file that is no UTF-8 by its path.

    A positive with no leaves reaches no leaf's recall, a negative with leaves reaches one, an
    unknown leaf matches nothing, and a unit listed twice counts twice.
    """

    path = tmp_path / "units.jsonl"
    if isinstance(lines, bytes):
        path.write_bytes(lines)
    else:
        path.write_text(
            "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
        )

    with pytest.raises(ValueError, match=re.escape(f"{path}{reason}")):
        read_units(path)


def record_twice(text: str) -> str:
    """The records with the first one appended again."""

    return text + text.split("\n")[0] + "\n"


def first_record_split(text: str) -> str:
    """The records with the first one's last call under the second version and its other calls as written."""

    first, rest = text.split("\n", 1)

    return "2026-12-27.1".join(first.rsplit("2026-12-26.1", 1)) + "\n" + rest


@pytest.mark.parametrize(
    ("aged_by", "reason"),
    [
        (record_twice, "record {session} {uuid} appears twice"),
        (
            first_record_split,
            "record {session} {uuid} carries the question versions 2026-12-26.1, 2026-12-27.1 across its calls",
        ),
    ],
    ids=["a record twice", "a record whose calls disagree on their version"],
)
def test_a_records_file_the_audit_never_writes_is_refused_by_the_report(
    aged_by: Callable[[str], str], reason: str, tmp_path: Path
) -> None:
    """A record twice would count its unit twice in recorded, every rate and the agreement, and a record whose calls disagree on their version belongs to no block; the audit writes neither, so the report refuses each by name and writes nothing."""

    records = tmp_path / "records.jsonl"
    records.write_text(aged_by(RECORDS.read_text(encoding="utf-8")), encoding="utf-8")
    out = tmp_path / "report.json"
    session, uuid = FIRST_RECORD

    with pytest.raises(SystemExit) as refusal:
        reported([str(records), "--units", str(UNITS), "--out", str(out)])

    assert str(refusal.value) == (
        f"calibration report: {reason.format(session=session, uuid=uuid)}"
    )
    assert not out.exists()


@pytest.mark.parametrize(
    ("model", "base", "changes"),
    [
        (Rates, UNREACHED, {"precision": 0.0}),
        (Rates, UNREACHED, {"recall": None}),
        (Rates, UNREACHED, {"false_positives": 1}),
        (
            Agreement,
            UNCOMPARED,
            {"rates": [{"threshold": 0.5, "agreed": 0, "rate": 0.0}]},
        ),
        (Agreement, UNCOMPARED, {"compared": 2}),
        (
            Agreement,
            UNCOMPARED,
            {"compared": 2, "rates": [{"threshold": 0.5, "agreed": 3, "rate": 1.0}]},
        ),
    ],
    ids=[
        "a precision of zero where nothing divides",
        "a recall undefined where something does",
        "a count that divides beside None",
        "an agreement rate where nothing was compared",
        "an agreement undefined where something was",
        "more agreed than compared",
    ],
)
def test_a_ratio_between_defined_and_undefined_is_refused(
    model: type[Rates | Agreement], base: dict[str, object], changes: dict[str, object]
) -> None:
    """A writer that put zero where nothing divides, None beside a count that does, or more agreed than compared would land as a plausible number; the contracts refuse it."""

    with pytest.raises(ValidationError):
        model.model_validate({**base, **changes})


def test_the_units_files_leaves_are_the_leaf_questions_of_the_find_call() -> None:
    """The units file's leaves and the find call's leaf questions are two lists in two modules: a leaf renamed or added in one and not the other would leave a label no answer matches, and the report would show it as all negatives."""

    assert get_args(Leaf) == (*LEAVES, RESTATED)

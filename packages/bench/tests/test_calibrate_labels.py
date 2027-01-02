"""The labels file reader over the hand-written example under tests/data/calibrate, its refusals, and the gate contract's own rules.

Pinned: the example reads whole as the rows the helper's truth writes, its check columns keyed
by the example profiles' four lines' text hashes with the profile hash and place beside, so the
file and the tables every later pin rests on cannot drift apart; every refusal by line, column
and kind with no cell's text in it; and the contract's rules over what the reader never builds
and over a record no gate would write.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.calibrate import (
    LABELS,
    check_keys,
    expected_rows,
    labels_text,
    named_profiles,
)
from pydantic import BaseModel

from thirdviewbench.contracts.calibration_gate import (
    Agreement,
    GatedColumn,
    GateRecord,
    LabelsFile,
    ProfileGate,
    Skim,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.run import MEMBER_NAME
from thirdviewbench.contracts.score import SCORING_VERSION
from thirdviewbench.data.build.folder.hashes import file_hash
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.score.calibrate_labels import CalibrateError, read_labels
from thirdviewbench.score.pass_lines import PASS_LINES

# A text a cell might hold that no refusal line may carry.
PLANTED = "maybe-the-password-is-here"

# A change to the example file: its lines to the bytes written.
type Changed = Callable[[list[str]], bytes]

HASH_A = "a" * 64
HASH_B = "b" * 64


def test_the_example_labels_read_whole_as_the_truth_table_keyed_by_the_profiles_lines() -> (
    None
):
    """The labels file and the helper's tables are two spellings of one example: the file reads as the rows the truth writes, under the four lines' text hashes in the profiles' order, and its sha256 is the file's."""

    keys = check_keys(named_profiles())

    read = read_labels(LABELS)

    assert read == LabelsFile(
        columns=keys, rows=expected_rows(), sha256=file_hash(LABELS)
    )
    assert LABELS.read_text(encoding="utf-8") == labels_text(keys, read.rows)


def lines_of(text: str) -> list[str]:
    """The file's lines without their newlines."""

    return text.splitlines()


def joined(lines: list[str]) -> bytes:
    """The lines as the file's bytes."""

    return "".join(line + "\n" for line in lines).encode("utf-8")


def with_header(header: str) -> Changed:
    """The file with its header line replaced."""

    return lambda lines: joined([header, *lines[1:]])


def with_cell(line: int, column: int, text: str) -> Changed:
    """The file with one cell replaced, the line counted from one and the column from one."""

    def changed(lines: list[str]) -> bytes:
        cells = lines[line - 1].split(",")
        cells[column - 1] = text
        return joined([*lines[: line - 1], ",".join(cells), *lines[line:]])

    return changed


def header_with(column: int, text: str) -> Changed:
    """The file with one header cell replaced."""

    return with_cell(1, column, text)


def without_last_cell(line: int) -> Changed:
    """The file with a line's last cell dropped."""

    def changed(lines: list[str]) -> bytes:
        cut = lines[line - 1].rpartition(",")[0]
        return joined([*lines[: line - 1], cut, *lines[line:]])

    return changed


def with_line_again(line: int, at: int) -> Changed:
    """The file with one line written again at another line's place."""

    def changed(lines: list[str]) -> bytes:
        return joined([*lines[: at - 1], lines[line - 1], *lines[at:]])

    return changed


def then(first: Changed, second: Changed) -> Changed:
    """The file with both changes, the first applied first."""

    return lambda lines: second(lines_of(first(lines).decode("utf-8")))


REFUSED: list[tuple[str, Changed, str]] = [
    ("empty", lambda _lines: b"", "header: missing"),
    ("first column", header_with(1, "id"), "header: column 1 is not reply"),
    ("skim column", header_with(2, PLANTED), "header: column 2 is not skim"),
    ("facts column", header_with(3, "fact"), "header: column 3 is not facts"),
    (
        "last column",
        header_with(8, PLANTED),
        "header: the last column is not outcome",
    ),
    (
        "too few",
        with_header("reply,skim,facts"),
        "header: fewer columns than reply, skim, facts and outcome",
    ),
    (
        "check column",
        header_with(5, f"check:{PLANTED}"),
        "header: column 5 is no check column",
    ),
    (
        "check column place",
        header_with(6, f"check:{HASH_A}:{HASH_B}:01"),
        "header: column 6 is no check column",
    ),
    (
        "line keyed again",
        then(
            header_with(4, f"check:{HASH_A}:{HASH_B}:0"),
            header_with(7, f"check:{HASH_A}:{HASH_B}:3"),
        ),
        "header: column 7 keys the line column 4 keys",
    ),
    ("short row", without_last_cell(3), "line 3: 7 cell(s), 8 wanted"),
    ("blank line", with_cell(4, 1, ""), "line 4: column 1: no reply id"),
    ("reply id", with_cell(4, 1, "R03"), "line 4: column 1: no reply id"),
    (
        "cell",
        with_cell(5, 2, PLANTED),
        "line 5: column 2: a cell outside yes, no and na",
    ),
    (
        "cell with a space",
        with_cell(6, 8, " yes"),
        "line 6: column 8: a cell outside yes, no and na",
    ),
    (
        "reply again",
        with_line_again(4, 9),
        "line 9: labels the reply line 4 labels",
    ),
    (
        "not UTF-8",
        lambda lines: b"\xff" + joined(lines),
        "not UTF-8 text, invalid start byte at byte 0",
    ),
    ("no CSV", with_cell(2, 3, '"a"b'), "line 2: no CSV"),
    (
        "a place of thousands of digits",
        header_with(4, f"check:{HASH_A}:{HASH_B}:{'9' * 5000}"),
        "header: column 4 is no check column",
    ),
]


@pytest.mark.parametrize(
    ("changed", "expected"),
    [pytest.param(changed, expected, id=name) for name, changed, expected in REFUSED],
)
def test_a_labels_file_outside_its_shape_is_refused_by_line_column_and_kind(
    tmp_path: Path, changed: Changed, expected: str
) -> None:
    """A refusal that echoed a cell would print whatever a reader typed, a planted text among it: each is said by the line, the column and the kind alone, the planted text in none."""

    lines = lines_of(LABELS.read_text(encoding="utf-8"))
    path = tmp_path / "labels.csv"
    path.write_bytes(changed(lines))

    with pytest.raises(CalibrateError) as refused:
        read_labels(path)

    assert str(refused.value) == expected
    assert PLANTED not in str(refused.value)


def agreement(rows: int, agreed: int, rate: float | None) -> dict[str, object]:
    """An agreement document."""

    return {"rows": rows, "agreed": agreed, "rate": rate}


def gated(
    rows: int, agreed: int, rate: float | None, passes: bool
) -> dict[str, object]:
    """A gated column's document."""

    return {**agreement(rows, agreed, rate), "passes": passes}


def skim(
    rows: int,
    agreed: int,
    passes: bool,
    as_a: dict[str, object],
    as_b: dict[str, object],
    baseline: dict[str, object],
) -> dict[str, object]:
    """A skim document, its rate from its counts."""

    rate = None if rows == 0 else agreed / rows

    return {
        **gated(rows, agreed, rate, passes),
        "faster_as_a": as_a,
        "faster_as_b": as_b,
        "word_count_baseline": baseline,
        "left_out": {"identical": 0, "no_preference": 0},
    }


def profile_gate(verdict: str, checks: list[dict[str, object]]) -> dict[str, object]:
    """A profile's gate document with skim and facts passing, the checks and the verdict as given."""

    return {
        "profile": "example/guide",
        "profile_hash": HASH_A,
        "stale": 0,
        "unvoted": 0,
        "skim": skim(
            14,
            13,
            True,
            agreement(7, 7, 1.0),
            agreement(7, 6, 6 / 7),
            agreement(14, 10, 10 / 14),
        ),
        "facts": gated(18, 17, 17 / 18, True),
        "checks": checks,
        "outcome": agreement(9, 8, 8 / 9),
        "verdict": verdict,
    }


def record(panel: list[str], profiles: list[dict[str, object]]) -> dict[str, object]:
    """A gate record's document."""

    return {
        "panel": panel,
        "questions_sha256": HASH_B,
        "prompts_sha256": HASH_A,
        "modality": "image",
        "labels_sha256": HASH_A,
        "pass_line": PASS_LINES,
        "scoring_version": SCORING_VERSION,
        "unmatched_columns": 0,
        "profiles": profiles,
    }


CHECK = {**gated(10, 9, 0.9, True), "place": 0, "text_hash": HASH_A}
ROW = {
    "reply": "r01",
    "skim": "yes",
    "facts": "no",
    "checks": ["na"],
    "outcome": "yes",
}
KEY = {"text_hash": HASH_A, "profile_hash": HASH_B, "place": 0}

RULES: list[tuple[str, type[BaseModel], dict[str, object], str]] = [
    (
        "cells off columns",
        LabelsFile,
        {"columns": [KEY], "rows": [{**ROW, "checks": []}], "sha256": HASH_A},
        "rows.0.checks: holds another count of cells than the file has check columns",
    ),
    (
        "column again",
        LabelsFile,
        {"columns": [KEY, {**KEY, "place": 1}], "rows": [], "sha256": HASH_A},
        "columns.1.text_hash: keys the line column 1 keys",
    ),
    (
        "reply again",
        LabelsFile,
        {"columns": [KEY], "rows": [ROW, {**ROW, "skim": "no"}], "sha256": HASH_A},
        "rows.1.reply: labels the reply row 1 labels",
    ),
    (
        "rate over no row",
        Agreement,
        agreement(0, 0, 0.0),
        "rate: is None exactly when no row carries a label, else agreed over rows to four places",
    ),
    (
        "rate off its counts",
        Agreement,
        agreement(14, 13, 0.5),
        "rate: is None exactly when no row carries a label, else agreed over rows to four places",
    ),
    (
        "agreed past rows",
        Agreement,
        agreement(2, 3, 1.0),
        "agreed: agrees on more rows than carry a label",
    ),
    (
        "nine in ten fails",
        GatedColumn,
        gated(10, 9, 0.9, False),
        "passes: is true exactly when at least nine in ten labeled rows agree",
    ),
    (
        "eight in ten passes",
        GatedColumn,
        gated(10, 8, 0.8, True),
        "passes: is true exactly when at least nine in ten labeled rows agree",
    ),
    (
        "no row passes",
        GatedColumn,
        gated(0, 0, None, True),
        "passes: is true exactly when at least nine in ten labeled rows agree",
    ),
    (
        "orders off skim",
        Skim,
        skim(
            14,
            12,
            True,
            agreement(7, 7, 1.0),
            agreement(7, 6, 6 / 7),
            agreement(14, 10, 10 / 14),
        ),
        "faster_as_a: the two orders' rows and agreed sum to skim's",
    ),
    (
        "baseline off skim",
        Skim,
        skim(
            14,
            13,
            True,
            agreement(7, 7, 1.0),
            agreement(7, 6, 6 / 7),
            agreement(12, 10, 10 / 12),
        ),
        "word_count_baseline: is over other rows than skim's",
    ),
    (
        "orders uneven",
        Skim,
        skim(
            10,
            10,
            True,
            agreement(9, 9, 1.0),
            agreement(1, 1, 1.0),
            agreement(10, 5, 0.5),
        ),
        "faster_as_a: holds other rows than faster_as_b",
    ),
    (
        "skim level with the baseline passes",
        Skim,
        skim(
            14,
            13,
            True,
            agreement(7, 7, 1.0),
            agreement(7, 6, 6 / 7),
            agreement(14, 13, 13 / 14),
        ),
        "passes: is true exactly when at least nine in ten rows agree and more rows than the word-count baseline's",
    ),
    (
        "checks out of order",
        ProfileGate,
        profile_gate("calibrated", [{**CHECK, "place": 1}]),
        "checks: lists the check lines out of the profile's order",
    ),
    (
        "calibrated over a failing line",
        ProfileGate,
        profile_gate(
            "calibrated", [{**CHECK, "agreed": 8, "rate": 0.8, "passes": False}]
        ),
        "verdict: is calibrated exactly when skim, facts and every check column pass",
    ),
    (
        "greyed over passing columns",
        ProfileGate,
        profile_gate("greyed", [CHECK]),
        "verdict: is calibrated exactly when skim, facts and every check column pass",
    ),
    (
        "a profile name outside the bounded shape",
        ProfileGate,
        {**profile_gate("calibrated", [CHECK]), "profile": "Neutral"},
        f"profile: String should match pattern '^{MEMBER_NAME}(\\+{MEMBER_NAME})*$'",
    ),
    (
        "judge again",
        GateRecord,
        record(
            ["example:judge-1", "example:judge-1"],
            [profile_gate("calibrated", [CHECK])],
        ),
        "panel.1: names a judge entry 1 names",
    ),
    (
        "profile again",
        GateRecord,
        record(
            ["example:judge-1"],
            [profile_gate("calibrated", [CHECK]), profile_gate("calibrated", [CHECK])],
        ),
        "profiles.1.profile: names a profile entry 1 names",
    ),
]


@pytest.mark.parametrize(
    ("model", "document", "expected"),
    [pytest.param(*case[1:], id=case[0]) for case in RULES],
)
def test_the_contract_refuses_what_the_reader_never_builds_and_a_record_no_gate_writes(
    model: type[BaseModel], document: dict[str, object], expected: str
) -> None:
    """A record whose verdict or passes disagreed with its counts would be read by the score command as the gate's word: each rule across fields is held by the contract, said by place and reason."""

    with pytest.raises(RefusalError) as refused:
        validated(document, model)

    assert str(refused.value) == expected

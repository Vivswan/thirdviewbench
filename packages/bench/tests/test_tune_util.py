"""The shared guards: the one comparison helper at the exact boundaries the gate and the replay read, the held-out path rule, the once-only guard, the key=value arguments, and the JSON lines reader's refusal by line."""

from pathlib import Path

import pytest
from helpers.tune import given
from pydantic import BaseModel

from thirdviewbench.data.tune.util import (
    above,
    at_least,
    at_most,
    below,
    close,
    complete,
    held_out_parts,
    key_values,
    read_lines,
    require_absent,
    require_tune_side,
    resolved,
)


def test_a_gain_of_exactly_the_floor_never_clears_and_a_gain_of_exactly_the_margin_always_does() -> (
    None
):
    """Codex's two cases: 1/20 - 1/25 is 0.010000000000000002 in floating point and must not read as strictly over 0.01; 21/140 - 21/150 is 0.009999999999999981 and must read as at least 0.01."""

    assert not above(1 / 20 - 1 / 25, 0.01)
    assert at_least(21 / 140 - 21 / 150, 0.01)
    assert above(0.0101, 0.01)
    assert not at_least(0.0099, 0.01)


@pytest.mark.parametrize(
    ("value", "bar", "reaches"),
    [
        (0.85, 0.85, True),
        (0.75, 0.75, True),
        (0.8499999999, 0.85, True),
        (0.849, 0.85, False),
    ],
)
def test_the_probability_bars_read_equality_as_reached(
    value: float, bar: float, reaches: bool
) -> None:
    """P(delta > 0) at exactly 0.85 or 0.75 clears; a hair under by floating point clears too; a real shortfall does not."""

    assert at_least(value, bar) == reaches


def test_the_retention_cap_and_the_leaf_lines_read_their_edges_the_same_way() -> None:
    """A retention of exactly 0.12 stays within the cap; a baseline leaf at exactly 0.20 is measured as at the floor; a winner leaf at exactly 0.05 is not below the collapse line, at 0.0499 it is."""

    assert at_most(0.12, 0.12)
    assert not at_most(0.1201, 0.12)
    assert at_least(0.20, 0.20)
    assert not below(0.05, 0.05)
    assert below(0.0499, 0.05)
    assert close(0.1 + 0.2, 0.3)
    assert not close(0.3, 0.31)


@pytest.mark.parametrize(
    ("path", "held"),
    [
        ("work/audit/tune/val/baseline/records.jsonl", ["val"]),
        ("work/audit/tune/round-0/val-1/records.jsonl", ["val-1"]),
        ("work/audit/tune/sealed/winner/records.jsonl", ["sealed"]),
        ("work/x/Sealed.baseline/units.jsonl", ["Sealed.baseline"]),
        ("work/audit/tune/rounds/1/find/tune/records.jsonl", []),
        ("work/evaluation/values/valid/units.jsonl", []),
    ],
)
def test_a_held_out_folder_is_named_by_a_whole_part(path: str, held: list[str]) -> None:
    """The parts val and sealed are matched as whole parts, alone or before a dash, an underscore or a dot, so evaluation and valid never trip the second net and val-1 does."""

    assert held_out_parts(Path("/root") / path) == held


def test_the_tune_side_guard_names_the_part() -> None:
    """A proposer's input from Val or Sealed is refused by the part that named it."""

    require_tune_side(given(Path("/root/work/rounds/1/tune/records.jsonl")))
    with pytest.raises(
        ValueError,
        match="sits under a Val or Sealed folder, which never reaches a proposer",
    ):
        require_tune_side(given(Path("/root/work/sealed/records.jsonl")))


def test_what_is_written_once_is_refused_the_second_time(tmp_path: Path) -> None:
    """The once-only guard names the path and what it is."""

    path = tmp_path / "lock.json"
    require_absent(given(path), "the lock")
    path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(
        ValueError, match=r"lock.json: the lock is already there and is written once"
    ):
        require_absent(given(path), "the lock")


def test_key_values_take_a_subset_and_complete_asks_for_the_rest() -> None:
    """STRATUM=FILE arguments may name some strata; a command that needs both says which is missing."""

    table = key_values(["random=a.json"], ("random", "keyword"), "--tune")

    assert table == {"random": "a.json"}
    with pytest.raises(ValueError, match="--tune: missing keyword"):
        complete(table, ("random", "keyword"), "--tune")
    with pytest.raises(ValueError, match="is not one of random, keyword"):
        key_values(["other=a.json"], ("random", "keyword"), "--tune")
    with pytest.raises(ValueError, match="random given twice"):
        key_values(["random=a", "random=b"], ("random", "keyword"), "--tune")


def test_a_json_lines_file_is_refused_by_its_line(tmp_path: Path) -> None:
    """A bad line is named by path and number, blank lines skipped, a missing file an empty list."""

    class Row(BaseModel):
        value: int

    path = tmp_path / "rows.jsonl"
    path.write_text('{"value": 1}\n\n{"value": "x"}\n', encoding="utf-8")

    assert read_lines(Row, given(tmp_path / "none.jsonl")) == []
    with pytest.raises(ValueError, match=r"rows\.jsonl:3: value"):
        read_lines(Row, given(path))


def test_a_relative_path_in_a_record_is_from_the_records_folder(tmp_path: Path) -> None:
    """A Runs record names its files from where it sits; an absolute path stays."""

    record = tmp_path / "val" / "runs.json"

    assert (
        resolved(record, Path("run-1/records.jsonl"))
        == (tmp_path / "val" / "run-1" / "records.jsonl").resolve()
    )
    assert resolved(record, Path("/elsewhere/units.jsonl")) == Path(
        "/elsewhere/units.jsonl"
    )

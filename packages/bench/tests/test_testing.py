"""The package's test helpers refuse the shapes they cannot stage by place and kind alone, and the funnel blanking reaches the top-level fields alone.

What would drift silently without this: the CSV writer's own refusal of a stray column prints
the stored key; a staged JSON file of an unsupported shape was skipped, so a fresh staging lost
the file and a repeated one kept stale bytes; and a blanking by field name alone reached a count
under facts keyed alike, so a changed count compared equal.
"""

from pathlib import Path

import pytest

from thirdviewbench.testing import pinnable, write_rows
from thirdviewbench.testing.staging import staged_file

# A sentence planted where a value belongs: no refusal carries it.
PLANTED = "a sentence the row planted"

# A funnel in the writer's form: a count under facts named like the top-level sources code, the two unpinnable fields last.
FUNNEL = (
    "{\n"
    '  "facts": {\n'
    '    "sources_code": %d,\n'
    '    "wall_seconds": 3\n'
    "  },\n"
    '  "wall_seconds": %s,\n'
    '  "sources_code": {\n'
    '    "kind": "tree",\n'
    '    "id": "%s"\n'
    "  }\n"
    "}\n"
)


def test_a_csv_row_with_a_column_outside_the_header_is_refused_by_position(
    tmp_path: Path,
) -> None:
    """The second row's stray column is refused as `row 2`, the key itself in no line, and nothing is written."""

    rows = [{"id": "a"}, {"id": "b", PLANTED: 1}]

    with pytest.raises(
        ValueError, match=r"^row 2: a column outside the first row's$"
    ) as error:
        write_rows(tmp_path / "rows.csv", rows)

    assert PLANTED not in str(error.value)
    assert not (tmp_path / "rows.csv").exists()


@pytest.mark.parametrize("shape", ["lines", "parquet"])
def test_a_staged_json_file_of_a_scalar_is_refused_not_skipped(
    tmp_path: Path, shape: str
) -> None:
    """A .jsonl.json or .parquet.json file holding one string is a TypeError naming the shape, the string in no line, and the target is not written."""

    source = tmp_path / "rows.json"
    source.write_text(f'"{PLANTED}"', encoding="utf-8")

    with pytest.raises(
        TypeError, match="neither a list of rows nor one document"
    ) as error:
        staged_file(source, tmp_path / "rows", shape)

    assert PLANTED not in str(error.value)
    assert not (tmp_path / "rows").exists()


def test_the_blanking_reaches_the_top_level_fields_alone() -> None:
    """Two funnels differing in the top-level wall time and sources code alone compare equal under pinnable; two differing in a count under facts named sources_code do not; the blanked keys keep their indent."""

    assert pinnable(FUNNEL % (1, "0.7", "a" * 64)) == pinnable(
        FUNNEL % (1, "1.1", "b" * 64)
    )
    assert pinnable(FUNNEL % (1, "0.7", "a" * 64)) != pinnable(
        FUNNEL % (2, "0.7", "a" * 64)
    )
    blanked = pinnable(FUNNEL % (1, "0.7", "a" * 64))
    assert '\n  "wall_seconds": null,\n' in blanked
    assert '\n  "sources_code": null\n' in blanked

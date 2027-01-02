"""The companion gate over helpers.survey_companion's hand-written source and companion: a read passes by the declaration's text alone, before any file is touched and before any kept answer is handed out.

What would drift silently: a table in the opener's form over one folder spelled two ways would
enter the opener's listing, shift the instruction ids and read as a human turn; a listing or a
table another declaration read would answer a boundary whose revision table lacks the commit; a
read the gate refused would be kept and refuse the next boundary's admitted read.
"""

from pathlib import Path

import pytest
from helpers.survey_companion import (
    ALPHA_PATH,
    BETA_PATH,
    COMMIT,
    FILES,
    LATER_COMMIT,
    NAME,
    PREP,
    REVISIONS,
    declared_on,
    disk_declaration,
    part_of,
    repository_companion,
    source_with,
    written_folder,
)
from test_survey_companion_field import (
    FIELD_CSV,
    TABLE_CSV,
    WHERE,
    csv_text,
    disk_field,
)

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.companion import Companion
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources import declared
from thirdviewbench.data.survey.sources.companion import Listings
from thirdviewbench.data.survey.sources.declared import (
    OUTSIDE_DECLARED,
    Boundary,
    OutsideDeclaredError,
    Tables,
)

# The table rule's sentence, as the contract refuses it at the table and as the declaration refuses it over the folders resolved; and the spelling rule's, as the contract refuses a repository at construction.
TABLE_IN_FORM = "has a table path in one of the prep's forms"
SPELLED_TWICE = "has a repository not in its one spelling"

# A third instruction file, listed by the right-hand folder of the two-folders test alone.
GAMMA_PATH = "tasks/DNA/gamma/instruction.md"

# A revision table of the later commit alone: a boundary over it admits no read at the first.
LATER_ONLY = [{"since": None, "commit": LATER_COMMIT}]


@pytest.fixture(autouse=True)
def fresh_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process's listings and tables empty, as a worker starts, so no test reads another's."""

    monkeypatch.setattr(companions, "LISTINGS", Listings())
    monkeypatch.setattr(declared, "TABLES", Tables())


def test_the_table_in_the_opener_s_form_is_refused_however_the_one_folder_is_spelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over one folder on disk a table in the opener prep's form is refused however the field part spells the folder: with a trailing slash at the repository by the contract, relative to the process's folder at the table by the declaration.

    The declaration compares the folders resolved. The same table over another folder passes, the
    two parts reading two repositories, and the relative spelling reads the table outside the form
    as the opener's folder; neither refusal carries a folder.
    """

    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: csv_text()})
    monkeypatch.chdir(tmp_path)
    relative = str(folder.relative_to(tmp_path))
    in_form = {**FIELD_CSV, "table": ALPHA_PATH}

    def declaration(repository: str, columns: dict[str, str]) -> dict[str, object]:
        field = {**disk_field(folder, columns), "repository": repository}

        return {**disk_declaration(folder), "field": field}

    with pytest.raises(RefusalError) as trailing:
        source_with((), declaration(f"{folder}/", in_form))
    with pytest.raises(
        ValueError, match=f"^companion field table: {TABLE_IN_FORM}$"
    ) as resolved:
        Boundary.of(source_with((), declaration(relative, in_form)))
    elsewhere = Boundary.of(
        source_with((), declaration(str(tmp_path / "elsewhere"), in_form))
    )
    outside = Boundary.of(source_with((), declaration(relative, FIELD_CSV)))
    with outside.positioned(WHERE):
        alpha = outside.companion_field("run-alpha", None)
        listed = sorted(
            companions.listing(outside, part_of(outside.companion), COMMIT, NAME)
        )

    assert trailing.value.problems() == [f"companion.field.repository: {SPELLED_TWICE}"]
    assert elsewhere.declaration.field_root != elsewhere.declaration.opener_root
    assert outside.declaration.field_root == outside.declaration.opener_root
    assert (alpha.text, listed) == ("mathematics", [ALPHA_PATH, BETA_PATH])
    assert str(tmp_path) not in str(trailing.value) + str(resolved.value)


def test_the_kept_table_answers_a_boundary_only_behind_its_own_admission_in_either_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table one boundary read and kept answers no boundary whose revision table lacks the commit, and a read the gate refused is never kept.

    In either order the admitted read gets the rows and the other the refusal at the table's
    position, one table kept.
    """

    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: csv_text()})
    reading = declared_on(
        Companion(
            **{**disk_declaration(folder), "field": disk_field(folder, FIELD_CSV)}
        )
    )
    excluded = declared_on(
        Companion(field={**disk_field(folder, FIELD_CSV), "revisions": LATER_ONLY})
    )
    assert reading.field_part is not None and excluded.field_part is not None

    rows = reading.companion_table(reading.field_part, COMMIT)
    with pytest.raises(OutsideDeclaredError) as after_a_read:
        excluded.companion_table(excluded.field_part, COMMIT)
    kept_after = list(declared.TABLES.by_key.values())
    monkeypatch.setattr(declared, "TABLES", Tables())
    with pytest.raises(OutsideDeclaredError) as before_a_read:
        excluded.companion_table(excluded.field_part, COMMIT)
    again = reading.companion_table(reading.field_part, COMMIT)

    assert rows["run-alpha"] == "mathematics"
    assert (after_a_read.value.kind, before_a_read.value.kind) == (
        f"companion table 1: {OUTSIDE_DECLARED}",
        f"companion table 1: {OUTSIDE_DECLARED}",
    )
    assert again == rows
    assert kept_after == [rows] and list(declared.TABLES.by_key.values()) == [rows]


def test_the_kept_listing_answers_a_boundary_only_behind_its_own_admission_in_either_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing one boundary made and kept answers no boundary whose revision table lacks the commit, and a listing the gate refused is never kept.

    In either order the admitted read gets the paths and the other the refusal, one listing kept.
    """

    folder = written_folder(tmp_path)
    listed = repository_companion(
        host="disk", repository=str(folder), revisions=REVISIONS, prep=PREP
    )
    later_only = repository_companion(
        host="disk", repository=str(folder), revisions=LATER_ONLY, prep=PREP
    )
    reading, excluded = declared_on(listed), declared_on(later_only)

    paths = sorted(companions.listing(reading, part_of(listed), COMMIT, NAME))
    with pytest.raises(OutsideDeclaredError) as after_a_read:
        companions.listing(excluded, part_of(later_only), COMMIT, NAME)
    kept_after = len(companions.LISTINGS.by_key)
    monkeypatch.setattr(companions, "LISTINGS", Listings())
    with pytest.raises(OutsideDeclaredError) as before_a_read:
        companions.listing(excluded, part_of(later_only), COMMIT, NAME)
    again = sorted(companions.listing(reading, part_of(listed), COMMIT, NAME))

    assert paths == again == [ALPHA_PATH, BETA_PATH]
    assert (after_a_read.value.kind, before_a_read.value.kind) == (
        OUTSIDE_DECLARED,
        OUTSIDE_DECLARED,
    )
    assert (kept_after, len(companions.LISTINGS.by_key)) == (1, 1)


def test_two_folders_of_one_relative_spelling_keep_their_own_listing_and_table_under_two_working_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two declarations naming the folder `local` relative to the process's folder, each resolved under its own working directory, keep their own listing and table.

    In either order each boundary reads its own folder, the caches keyed on the admitted folder in
    canonical form and never on the spelling.
    """

    sides = {
        "left": (
            {ALPHA_PATH: FILES[ALPHA_PATH], BETA_PATH: FILES[BETA_PATH]},
            "mathematics",
        ),
        "right": (
            {BETA_PATH: FILES[BETA_PATH], GAMMA_PATH: FILES[ALPHA_PATH]},
            "physics",
        ),
    }
    boundaries: dict[str, Boundary] = {}
    for side, (files, value) in sides.items():
        folder = tmp_path / side / "local"
        for tail, text in {
            **files,
            TABLE_CSV: csv_text(rows=(("run-alpha", value),)),
        }.items():
            path = folder / COMMIT / tail
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        monkeypatch.chdir(tmp_path / side)
        local = Path("local")
        boundaries[side] = declared_on(
            Companion(
                **{**disk_declaration(local), "field": disk_field(local, FIELD_CSV)}
            )
        )

    def read(boundary: Boundary) -> tuple[list[str], str | None]:
        opener = boundary.repository_opener
        assert opener is not None
        with boundary.positioned(WHERE):
            listed = sorted(companions.listing(boundary, opener, COMMIT, NAME))
            field = boundary.companion_field("run-alpha", None).text

        return listed, field

    expected = {
        "left": ([ALPHA_PATH, BETA_PATH], "mathematics"),
        "right": ([GAMMA_PATH, BETA_PATH], "physics"),
    }
    for order in (("left", "right"), ("right", "left")):
        monkeypatch.setattr(companions, "LISTINGS", Listings())
        monkeypatch.setattr(declared, "TABLES", Tables())
        first = read(boundaries[order[0]])
        second = read(boundaries[order[1]])

        assert {order[0]: first, order[1]: second} == expected, order
        assert (len(companions.LISTINGS.by_key), len(declared.TABLES.by_key)) == (2, 2)

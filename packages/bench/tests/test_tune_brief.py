"""The brief generator.

The loop's pinned templates refused when their bytes move or their path names a held-out folder,
session ids anonymized under a salt kept outside the bundle, an error table that carries only
Tune-side counts and hashes, and a bundle written into a fresh folder that lists exactly what it
wrote and names no file outside itself.
"""

import json
import shutil
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS
from helpers.tune import (
    LEAVES,
    SESSIONS,
    given,
    log_of,
    loop_stub,
    placed,
    synthetic,
    truths_of,
)

from thirdviewbench.contracts.refusal import Place, file_place
from thirdviewbench.contracts.tune.inputs import FileRecord
from thirdviewbench.contracts.tune.loop import TemplatePins
from thirdviewbench.data.audit.questions import names_of
from thirdviewbench.data.tune.constants import FIND, OVERALL, TEMPLATES, Template
from thirdviewbench.data.tune.loop import pins_of
from thirdviewbench.data.tune.round.brief import (
    BUNDLE_FILE,
    ERROR_TABLE_FILE,
    INCUMBENT_PREFIX,
    SHIPPED_TEMPLATES,
    SectionBrief,
    anonymized,
    error_table,
    fields_of,
    history_of,
    pinned_texts,
    rendered,
    write_bundle,
)
from thirdviewbench.data.tune.util import probability_of_text, sha256_of

# The loop record as a brief's refusal names it, the argument's own name.
WHERE = file_place("loop.json")

# A stored incumbent name no brief may carry.
PLANTED_NAME = "plantedincumbent"

# The names a brief prints a stored question or leaf by: the tests' --questions file's.
NAMES = names_of(QUESTIONS.texts).questions

TRUTH = truths_of(48)


def copied_templates(tmp_path: Path) -> dict[Template, Path]:
    """The three shipped templates copied under tmp_path, so a test may change one."""

    folder = tmp_path / "templates"
    folder.mkdir()
    paths: dict[Template, Path] = {}
    for name in TEMPLATES:
        paths[name] = folder / f"{name}.md"
        shutil.copyfile(SHIPPED_TEMPLATES / f"{name}.md", paths[name])

    return paths


def small_readings() -> dict:
    """Two strata of an 8-unit reading with one false, one missed and one refused answer in the random stratum."""

    random = synthetic(1, units=8)
    keyword = synthetic(2, units=8)
    for reading in (random, keyword):
        reading.probability[OVERALL][:] = reading.truth[OVERALL].astype(float)
    random.probability[OVERALL][1] = 0.7
    random.probability[OVERALL][4] = 0.1
    random.answered[OVERALL][7] = False

    return {"random": {FIND: random}, "keyword": {FIND: keyword}}


def test_a_pinned_template_that_moved_or_sits_in_a_held_out_folder_is_refused(
    tmp_path: Path,
) -> None:
    """The loop holds each template's sha256; the generator renders the pinned bytes alone, and never a template under a val or sealed folder, however it was pinned."""

    paths = copied_templates(tmp_path)
    pins = pins_of(placed(paths), "2026-01-01T00:00:00+00:00")

    assert set(pinned_texts(pins, WHERE)) == set(TEMPLATES)
    paths["trimmer"].write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the trimmer template has moved"):
        pinned_texts(pins, WHERE)

    shutil.copyfile(SHIPPED_TEMPLATES / "trimmer.md", paths["trimmer"])
    held = tmp_path / "val" / "merger.md"
    held.parent.mkdir()
    held.write_text("# leaked\n", encoding="utf-8")
    forged = TemplatePins(
        pinned_at="2026-01-01T00:00:00+00:00",
        templates={
            **pins.templates,
            "merger": FileRecord(path=str(held), sha256=sha256_of(held)),
        },
    )
    with pytest.raises(
        ValueError,
        match="sits under a Val or Sealed folder, which never reaches a proposer",
    ):
        pinned_texts(forged, WHERE)


def test_anonymized_ids_are_stable_under_one_salt_and_differ_across_salts() -> None:
    """The same loop reads the same hash for a session; another salt reads another, so a bundle never leaks the id."""

    assert anonymized("s-alpha", "salt-one") == anonymized("s-alpha", "salt-one")
    assert anonymized("s-alpha", "salt-one") != anonymized("s-alpha", "salt-two")
    assert anonymized("s-alpha", "salt-one") != anonymized("s-beta", "salt-one")
    assert len(anonymized("s-alpha", "salt-one")) == 12
    assert "s-alpha" not in anonymized("s-alpha", "salt-one")


def test_the_error_table_carries_hashed_sessions_with_their_stratum_and_the_issued_lists() -> (
    None
):
    """Per question the false and the missed units by hashed session and stratum, the unanswered counted, per stratum every hash issued; a missing stratum is refused by name."""

    table = error_table(small_readings(), "salt", 0.5)

    overall = next(row for row in table.rows if row.question == OVERALL)
    assert overall.view == FIND
    assert overall.positives == 4
    assert [(entry.session, entry.stratum) for entry in overall.false] == [
        (anonymized(SESSIONS[1], "salt"), "random")
    ]
    assert [(entry.session, entry.stratum) for entry in overall.missed] == [
        (anonymized(SESSIONS[4], "salt"), "random")
    ]
    assert overall.unanswered == 1
    assert len(table.rows) == 11
    assert set(table.issued) == {"random", "keyword"}
    assert len(table.issued["random"]) == 8
    assert not any(session in json.dumps(table.model_dump()) for session in SESSIONS)
    with pytest.raises(
        ValueError, match="no Tune_keyword readings for the error table"
    ):
        error_table({"random": small_readings()["random"]}, "salt", 0.5)


def test_the_history_is_the_bare_bit_per_played_round(tmp_path: Path) -> None:
    """Accepted or rejected per prior round, a lost pick a rejection, keyed by the section."""

    rounds = log_of(tmp_path, ["accepted", "lost", "rejected", "lost"])

    assert history_of(rounds) == {
        FIND: ["accepted", "rejected", "rejected", "rejected"]
    }
    assert history_of([]) == {FIND: []}


def test_the_shipped_templates_render_with_the_generators_fields_and_no_other() -> None:
    """Every $field of the three templates is one the generator fills, the format among them, so no placeholder reaches a proposer; a template naming another is refused by the field."""

    table = error_table(small_readings(), "salt", 0.5)
    fields = fields_of(
        FIND,
        round_number=2,
        incumbent="baseline",
        table=table,
        history=["rejected"],
        leaves=LEAVES,
        names=(OVERALL, *LEAVES),
    )

    for name in TEMPLATES:
        text = rendered(
            (SHIPPED_TEMPLATES / f"{name}.md").read_text(encoding="utf-8"),
            fields,
            Place(name),
        )
        assert "$" not in text
        assert "round 2" in text
        assert "round 1 rejected" in text
        assert (
            "one .yaml file in YAML, in the shape of the set of record's file" in text
        )

    with pytest.raises(
        ValueError,
        match=r"x.md: the template names a field the generator does not fill",
    ):
        rendered("hello $secret", fields, Place("x.md"))


def test_the_bundle_is_a_fresh_folder_holding_exactly_what_it_lists_and_nothing_held_out(
    tmp_path: Path,
) -> None:
    """A bundle folder already there, one under a val folder, or a salt inside it is refused.

    A sound bundle holds the section's briefs and the table, lists exactly those files with
    their hashes, names no path of the loop, and carries no raw session id.
    """

    loop = loop_stub(TRUTH, root=str(tmp_path / "root"))
    table = error_table(small_readings(), "salt", 0.5)
    rounds = log_of(tmp_path, ["lost"], loop)
    salt = tmp_path / "salt.txt"
    salt.write_text("salt\n", encoding="utf-8")
    out = tmp_path / "bundle"
    # The incumbent under a planted stored name: the briefs name it by its file's hash prefix and never by the name.
    incumbent = loop.baseline.model_copy(update={"name": PLANTED_NAME})
    sections = {FIND: SectionBrief(incumbent, history_of(rounds)[FIND])}

    with pytest.raises(
        ValueError,
        match="sits under a Val or Sealed folder, which never reaches a proposer",
    ):
        write_bundle(
            given(tmp_path / "val" / "bundle"),
            loop=loop,
            round_number=2,
            salt=given(salt),
            table=table,
            sections=sections,
            where=WHERE,
            names=NAMES,
        )

    with pytest.raises(ValueError, match="the salt sits inside the bundle"):
        write_bundle(
            given(out),
            loop=loop,
            round_number=2,
            salt=given(out / "salt.txt"),
            table=table,
            sections=sections,
            where=WHERE,
            names=NAMES,
        )

    bundle = write_bundle(
        given(out),
        loop=loop,
        round_number=2,
        salt=given(salt),
        table=table,
        sections=sections,
        where=WHERE,
        names=NAMES,
    )

    assert sorted(path.name for path in (out / FIND).iterdir()) == [
        "merger.md",
        "proposer.md",
        "trimmer.md",
    ]
    briefs = [
        (out / FIND / name).read_text(encoding="utf-8")
        for name in ("merger.md", "proposer.md", "trimmer.md")
    ]
    assert all(loop.baseline.sha256[:INCUMBENT_PREFIX] in text for text in briefs)
    assert not any(PLANTED_NAME in text for text in briefs)
    assert sorted(path.name for path in out.iterdir()) == [
        BUNDLE_FILE,
        ERROR_TABLE_FILE,
        FIND,
    ]
    listed = {record.path for record in bundle.files}
    on_disk = {
        str(path.relative_to(out)) for path in out.rglob("*") if path.is_file()
    } - {BUNDLE_FILE}
    assert (
        listed
        == on_disk
        == {"find/proposer.md", "find/trimmer.md", "find/merger.md", ERROR_TABLE_FILE}
    )
    for record in bundle.files:
        assert sha256_of(out / record.path) == record.sha256
    written = "".join(
        path.read_text(encoding="utf-8") for path in out.rglob("*") if path.is_file()
    )
    assert not any(session in written for session in SESSIONS)
    assert "root" + "/round0.json" not in written and loop.rounds_path not in written
    assert json.loads((out / BUNDLE_FILE).read_text(encoding="utf-8"))["round"] == 2
    assert bundle.loop == loop.id
    with pytest.raises(ValueError, match="the bundle folder is already there"):
        write_bundle(
            given(out),
            loop=loop,
            round_number=2,
            salt=given(salt),
            table=table,
            sections=sections,
            where=WHERE,
            names=NAMES,
        )


def test_a_threshold_outside_the_unit_interval_never_reaches_a_bundle() -> None:
    """Codex's --threshold nan: the error table's threshold is read through the records' bound, so NaN, infinity and anything outside [0, 1] are refused before a table is built, and the flag's text is refused by name."""

    for bad in (float("nan"), float("inf"), 1.5, -0.1):
        with pytest.raises(ValueError):
            error_table(small_readings(), "salt", bad)
    with pytest.raises(ValueError, match="--threshold nan: not a probability"):
        probability_of_text("nan", "--threshold nan")

"""The companion's two preps and its forms: a companion carries the opener prep, the field prep or both, never neither; the field prep names the run's field its key is matched against; a declared form's fixed component names one file.

What would drift silently: a companion carrying the field prep alone, the shape a source whose
opening turn is logged declares over its repository's per-run table, would be refused at
construction or by the opener's place; a companion with neither prep would pass as a declaration
of nothing; a table keyed by the task would serve no run, every run's source id being its own; a
`*`, a `?` or a bracket inside a fixed component of a declared form would read as a pattern, so a
file the form does not spell would be listed, admitted or taken for the table.
"""

import json
import traceback
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.code import CODE
from helpers.survey_companion import (
    FILES,
    NAME,
    PLANTED,
    REVISIONS,
    declared_on,
    disk_declaration,
    example_run,
    opened_by,
    rows_file,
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
from thirdviewbench.contracts.survey.companion import (
    Companion,
    FieldFromRepository,
    shaped,
)
from thirdviewbench.contracts.survey.declared import Declared, FileEntry
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources.companion import CompanionError
from thirdviewbench.data.survey.sources.declared import companion_admits, fits
from thirdviewbench.data.survey.sources.records import (
    FIELD_ABSENT,
    CompanionField,
    RowShapeError,
)
from thirdviewbench.data.survey.worker import OUTSIDE_CONTRACT

# A template prep whose template path holds a `*` in a fixed component: the form spells that one file and no other.
STARRED_TEMPLATE = {
    "kind": "template",
    "template": "prompts/tem*.txt",
    "folder": "runs/{task}",
    "reads": ["a"],
}

# The declared part around a companion, as the funnel records it.
DECLARED_PART = {"subsets": [], "field_filters": {}, "skip_files": [], "model": None}

# The field prep over a table keyed by the run's task: the case column holds the task, shared by the reruns of one task.
FIELD_BY_TASK = {**FIELD_CSV, "key": "case", "key_from": "task"}


def field_only(folder: Path, columns: dict[str, str] = FIELD_CSV) -> dict[str, object]:
    """The declaration over the folder on disk carrying the field part alone, no opener part."""

    return {"field": disk_field(folder, columns)}


def fielded_folder(root: Path, table: str = csv_text()) -> Path:
    """The hand-written companion folder with the CSV table beside the instructions."""

    return written_folder(root, {**FILES, TABLE_CSV: table})


@pytest.mark.parametrize(
    ("path", "form", "has_shape", "admitted"),
    [
        ("runs/x/inst*.md", "runs/{task}/inst*.md", True, False),
        ("runs/x/instruction.md", "runs/{task}/inst*.md", False, False),
        ("runs/x/a.md", "runs/{task}/?.md", False, False),
        ("runs/x/a.md", "runs/{task}/[a].md", False, False),
        ("runs/x/[a].md", "runs/{task}/[a].md", True, False),
        ("runs/x/anything.md", "runs/{task}/*", True, True),
        ("runs/x/a/b.md", "runs/{task}/*", False, False),
        ("runs/x/instruction.md", "runs/{task}/instruction.md", True, True),
    ],
    ids=[
        "a star inside a fixed component spells itself",
        "a star inside a fixed component is no pattern",
        "a question mark is no pattern",
        "a bracket is no pattern",
        "a bracket spells itself",
        "the wildcard is any one component",
        "the wildcard is one component, not two",
        "a fixed name matches itself",
    ],
)
def test_a_fixed_component_of_a_form_matches_itself_alone_and_the_wildcard_is_a_whole_component(
    path: str, form: str, has_shape: bool, admitted: bool
) -> None:
    """A fixed component matches by exact equality and the wildcard is the whole component: the form's shape is the contract's, and the door admits a path of the shape in the slug's class alone, which no path holding a pattern character is."""

    assert shaped(path, form) is has_shape
    assert fits(path, form) is admitted


def test_a_template_path_with_a_star_in_a_fixed_component_admits_no_file_through_the_door(
    tmp_path: Path,
) -> None:
    """A template named by a pattern is admitted for no path: the form spells one file, `prompts/tem*.txt`, which no path of the slug's class is, and the file the pattern would match is outside the form; the folder form's files stay admitted."""

    companion = Companion(
        opener={
            "host": "disk",
            "repository": str(tmp_path),
            "revisions": REVISIONS,
            "prep": STARRED_TEMPLATE,
        }
    )

    assert not companion_admits(companion, "prompts/template.txt")
    assert not companion_admits(companion, "prompts/tem*.txt")
    assert companion_admits(companion, "runs/alpha/a")


def test_a_companion_carries_an_opener_prep_a_field_prep_or_both_and_neither_is_refused_at_the_prep(
    tmp_path: Path,
) -> None:
    """A companion with the field prep alone writes no prep key and reads back as itself, in a declared part too; one with neither part is refused at the opener's slot by the rule's sentence.

    One holding a value under a key of its own is refused by that key's position, the value in no
    line.
    """

    folder = written_folder(tmp_path)
    declaration = field_only(folder)
    companion = Companion(**declaration)
    line = companion.model_dump_json()
    part = Declared.model_validate({**DECLARED_PART, "companion": declaration})

    assert companion.opener is None
    assert companion.field == FieldFromRepository(**disk_field(folder, FIELD_CSV))
    assert "opener" not in companion.model_dump(mode="json")
    assert '"opener":' not in line
    assert Companion.model_validate_json(line) == companion
    assert part.companion == companion
    assert Declared.model_validate_json(part.model_dump_json()) == part
    with pytest.raises(RefusalError) as refused:
        source_with((), {})
    with pytest.raises(RefusalError) as planted:
        source_with((), {"planted_key": PLANTED})

    assert refused.value.problems() == [
        "companion.opener: has neither an opener part nor a field part"
    ]
    assert planted.value.problems() == [
        "companion: key 1 of 1: Extra inputs are not permitted"
    ]
    assert PLANTED not in "".join(traceback.format_exception(planted.value))


@pytest.mark.parametrize("place", ["log", "record"])
def test_a_field_only_companion_under_a_logged_or_record_opener_reads_the_field_and_rebuilds_nothing(
    place: str, tmp_path: Path
) -> None:
    """Under log or record a companion carrying the field prep alone is admitted: the run stands as read with no commit, and the field is read through the door; one carrying an opener prep is still refused as against the place."""

    folder = fielded_folder(tmp_path)
    companion = Companion(**field_only(folder))
    with_prep = Companion(**disk_declaration(folder))
    alpha = example_run("alpha")
    boundary = declared_on(companion)

    with boundary.positioned(WHERE):
        field = boundary.run_field(alpha)

    assert opened_by(alpha, companion, place, "group 0 row 1") == (alpha, None)
    assert field.text == "mathematics"
    with pytest.raises(CompanionError) as refused:
        opened_by(alpha, with_prep, place, "group 0 row 1")

    assert (
        str(refused.value)
        == f"{NAME}: group 0 row 1: {companions.PLACE_AGAINST_COMPANION}"
    )


def test_a_field_only_companion_under_the_companion_place_is_refused_as_against_the_place(
    tmp_path: Path,
) -> None:
    """Under companion there is nothing to rebuild by: a companion without an opener prep is the declaration fault the place names, by the row's position, and no run is opened."""

    companion = Companion(**field_only(written_folder(tmp_path)))

    with pytest.raises(CompanionError) as refused:
        opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")

    assert (
        str(refused.value)
        == f"{NAME}: group 0 row 1: {companions.PLACE_AGAINST_COMPANION}"
    )


def test_the_field_prep_names_the_run_s_field_its_key_is_matched_against(
    tmp_path: Path,
) -> None:
    """A table keyed by the task serves every run of the task, two reruns sharing one row; a table keyed by the source id serves each run alone, a rerun under its own id finding no row and counting the fact.

    The key's meaning is the declaration's: the run's field the key column is matched against
    is the prep's key_from, never the adapter's choice, and a prep without the word is refused
    where the word belongs.
    """

    first = example_run("alpha")
    rerun = first.model_copy(update={"source_id": "run-alpha-rerun"})
    by_task = csv_text(rows=(("alpha", "mathematics"),), header=("case", "domain"))
    folder = fielded_folder(tmp_path, by_task)
    task_keyed = declared_on(
        Companion(
            **{**disk_declaration(folder), "field": disk_field(folder, FIELD_BY_TASK)}
        )
    )
    id_folder = fielded_folder(tmp_path / "by-id")
    id_keyed = declared_on(
        Companion(
            **{**disk_declaration(id_folder), "field": disk_field(id_folder, FIELD_CSV)}
        )
    )

    with task_keyed.positioned(WHERE):
        shared = [task_keyed.run_field(run) for run in (first, rerun)]
    with id_keyed.positioned(WHERE):
        own = [id_keyed.run_field(run) for run in (first, rerun)]

    assert shared == [CompanionField("mathematics"), CompanionField("mathematics")]
    assert own == [CompanionField("mathematics"), CompanionField(None)]
    assert own[1].facts == {FIELD_ABSENT: 1}
    with pytest.raises(RefusalError) as refused:
        source_with(
            (),
            {
                **disk_declaration(folder),
                "field": disk_field(
                    folder, {k: v for k, v in FIELD_CSV.items() if k != "key_from"}
                ),
            },
        )

    assert refused.value.problems() == ["companion.field.key_from: Field required"]


def refusing_fielded(run: Run, field: CompanionField) -> Run:
    """A fielded rule that refuses two runs: the first by a raw pydantic error whose input is the planted sentence, the second by a house refusal; the others as the field module's rule fills them."""

    if run.source_id == "run-alpha":
        return Run.model_validate({**run.model_dump(), "verifiable": PLANTED})

    if run.source_id == "run-beta":
        raise RowShapeError(f"{NAME}: a field the rule refuses")

    return run.model_copy(update={"facts": {**run.facts, **field.facts}})


def test_a_fielded_rule_that_refuses_a_run_makes_an_unread_row_and_the_survey_goes_on(
    tmp_path: Path,
) -> None:
    """The fielded rule runs inside the row's try: a raw pydantic error it raises is the row's, kept by its type alone, and a house refusal by its kind; the survey completes, and the planted input reaches no output."""

    folder = fielded_folder(tmp_path)
    source = replace(
        source_with((FileEntry(path=str(rows_file(tmp_path))),), field_only(folder)),
        opener_place="log",
        fielded=refusing_fielded,
    )

    funnel = survey(
        Options(source=source, out=tmp_path / "out", code=CODE, tokenizer="words")
    )

    text = (tmp_path / "out" / "summaries.jsonl").read_text(encoding="utf-8")
    lines = {
        json.loads(line)["source_id"]: json.loads(line) for line in text.splitlines()
    }
    assert funnel.runs_in == 5
    assert lines["group 0 row 0"]["problems"] == [f"{OUTSIDE_CONTRACT}: bool_parsing"]
    assert lines["group 1 row 0"]["problems"] == ["a field the rule refuses"]
    assert [name for name in lines if name.startswith("run-")] == [
        "run-gamma",
        "run-delta",
        "run-epsilon",
    ]
    for output in sorted(
        path for path in (tmp_path / "out").rglob("*") if path.is_file()
    ):
        assert PLANTED not in output.read_text(encoding="utf-8"), output.name

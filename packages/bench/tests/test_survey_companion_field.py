"""The companion's per-run field over helpers.survey_companion's hand-written source and companion: each run's field by its own key at its revision through both hosts and formats, an absent key None with the fact counted, a broken table refused by kind.

What would drift silently: a run would take another run's field, or one from a revision other
than the opener's; a key or a value of the table would reach a refusal, a record or a traceback; a
broken table would pass as absent fields; the table in the repository would shift the opener's
ids; the host would be asked for the table once per run instead of once per revision; a source
whose declaration carries no field prep would read a table all the same.
"""

import json
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from helpers.code import CODE
from helpers.survey_companion import (
    ALPHA_PATH,
    BETA_PATH,
    COMMIT,
    DATED_ROWS,
    FILES,
    LATER_COMMIT,
    LATER_FILES,
    NAME,
    PREP,
    REPOSITORY,
    REVISIONS,
    RUNS,
    TREE_PATH,
    StandIn,
    declared_on,
    disk_declaration,
    part_of,
    rows_file,
    source_with,
    written_folder,
)
from pydantic import TypeAdapter

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import Domain
from thirdviewbench.contracts.survey.companion import (
    Companion,
    FieldFromRepository,
    revision_at,
)
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import PER_RUN, Run, RunDate
from thirdviewbench.data.survey.rules import UNREAD_KIND
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources import declared
from thirdviewbench.data.survey.sources.declared import (
    EMPTY_TABLE,
    OUTSIDE_COMPANION_FORM,
    OUTSIDE_DECLARED,
    Boundary,
    MissingError,
    OutsideDeclaredError,
    RefusedError,
    Tables,
)
from thirdviewbench.data.survey.sources.records import (
    DOMAIN_MISSING,
    DOMAIN_OUTSIDE_TABLE,
    FIELD_ABSENT,
    CompanionField,
    domain_of,
)
from thirdviewbench.data.survey.worker import OUTSIDE_CONTRACT
from thirdviewbench.testing import OUTPUTS

# The table's path under the repository in each format, beside the instructions and outside the opener's form.
TABLE_CSV = "tables/domains.csv"
TABLE_JSONL = "tables/domains.jsonl"

# A key and a value the table plants: no refusal, record or traceback below carries either.
PLANTED_KEY = "/example/planted-key"
PLANTED_VALUE = "/example/planted-value"

# The table's rows: alpha and beta each a domain, the planted row third; gamma has none.
ROWS = (
    ("run-alpha", "mathematics"),
    ("run-beta", "biology"),
    (PLANTED_KEY, PLANTED_VALUE),
)

# The field part's columns over each format's table, the run column the key, matched against the run's source id, and the domain column the text; the part's host and table of revisions come from the folder or the host it is declared over.
FIELD_CSV = {
    "table": TABLE_CSV,
    "format": "csv",
    "key": "run",
    "key_from": "source_id",
    "value": "domain",
}
FIELD_JSONL = {
    "table": TABLE_JSONL,
    "format": "jsonl",
    "key": "run",
    "key_from": "source_id",
    "value": "domain",
}

# The run's position the door is read at, which every refusal below opens with.
WHERE = "group 0 row 1"

# The instants of the dated table's test, one between the rows, one at the second, one after it, one before the first.
BETWEEN = "2026-03-01T00:00:00Z"
AT_SECOND = "2026-06-01T00:00:00Z"
AFTER = "2026-12-31T23:59:59Z"
BEFORE = "2025-01-01T00:00:00Z"


def disk_field(folder: Path, columns: dict[str, str]) -> dict[str, object]:
    """The field part hosted by the folder on disk, at the one revision, with the columns given."""

    return {
        "host": "disk",
        "repository": str(folder),
        "revisions": REVISIONS,
        **columns,
    }


def csv_text(
    rows: tuple[tuple[str, str], ...] = ROWS,
    header: tuple[str, str] = ("run", "domain"),
) -> str:
    """The rows as a CSV table under the header."""

    return "".join(",".join(cells) + "\n" for cells in (header, *rows))


def jsonl_text(
    rows: tuple[tuple[str, str], ...] = ROWS, key: str = "run", value: str = "domain"
) -> str:
    """The rows as a JSON Lines table, one object per row under the two column names."""

    return "".join(json.dumps({key: k, value: v}) + "\n" for k, v in rows)


# Each format's table: its path, its text and the field prep over it.
TABLES: dict[str, tuple[str, str, dict[str, str]]] = {
    "csv": (TABLE_CSV, csv_text(), FIELD_CSV),
    "jsonl": (TABLE_JSONL, jsonl_text(), FIELD_JSONL),
}


def companion_over(
    host: str,
    root: Path,
    stand_in: type[StandIn],
    table: str,
    data: bytes | None,
    field: dict[str, str],
) -> Companion:
    """The companion with the field prep over the opener's files and the table's bytes, none for no table: written under the root for the disk host, served by the stand-in for the github host."""

    if host == "disk":
        folder = written_folder(root)
        if data is not None:
            path = folder / COMMIT / table
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        return Companion(
            **{**disk_declaration(folder), "field": disk_field(folder, field)}
        )

    served = {path: text.encode() for path, text in FILES.items()}
    if data is not None:
        served[table] = data
    stand_in.files = served
    on_host = {"host": "github", "repository": REPOSITORY, "revisions": REVISIONS}

    return Companion(opener={**on_host, "prep": PREP}, field={**on_host, **field})


def date(at: str | None) -> RunDate | None:
    """The run's date at the instant, None for an undated run."""

    return None if at is None else RunDate(at=at, kind="event timestamp")


def fielded(run: Run, field: CompanionField) -> Run:
    """The companion source's fielded rule as an adapter with a field writes one.

    The survey reads the door under the run's source id, the row's id, and the text fills a
    slot of the run, the language slot standing in for the domain slot that lands separately.

    The fact rides in the run's facts.
    """

    return run.model_copy(
        update={
            "language": run.language if field.text is None else field.text,
            "facts": {**run.facts, **field.facts},
        }
    )


# The words an adapter's own table over the field admits, the test's stand-in for the domain words: the table's planted value is outside them.
FIELD_WORDS: TypeAdapter[Literal["mathematics", "biology"]] = TypeAdapter(
    Literal["mathematics", "biology"]
)


def validating_fielded(run: Run, field: CompanionField) -> Run:
    """A fielded rule that holds the field's text to the adapter's words through pydantic, as an adapter mapping the field to a closed set does, and raises pydantic's own error, which quotes the value, for a text outside them."""

    if field.text is not None:
        FIELD_WORDS.validate_python(field.text)

    return fielded(run, field)


# An adapter's table over the field for a source whose domain is the field's: the set's own words on the left, the contract's on the right.
DOMAIN_TABLE: dict[str, Domain] = {"quantum": "physics", "bio-lab": "biology"}


def domain_fielded(run: Run, field: CompanionField) -> Run:
    """A fielded rule of a per-run source whose domain is the companion's field: the field's text through the adapter's table, as domain_of maps it, an absent field leaving the domain None with its fact counted."""

    facts = {**run.facts, **field.facts}
    if field.text is None:
        return run.model_copy(update={"facts": facts})

    domain = domain_of(DOMAIN_TABLE, field.text, run.source)

    return run.model_copy(update={"domain": domain, "facts": facts})


@pytest.fixture(autouse=True)
def fresh_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process's tables empty, as a worker starts, so no test reads another's."""

    monkeypatch.setattr(declared, "TABLES", Tables())


@pytest.mark.parametrize("host", ["disk", "github"])
@pytest.mark.parametrize("table_format", ["csv", "jsonl"])
def test_the_table_yields_each_run_s_field_by_its_key_and_an_absent_key_is_none_with_the_fact(
    host: str, table_format: str, stand_in: type[StandIn], tmp_path: Path
) -> None:
    """Each run's field is the table's text under its own key, read once per revision through the boundary, and a key the table lacks is None with the fact counted.

    The planted row reads back whole, the control for the refusals below; the github host is
    asked once for the tree and once for the table, anonymously, and the disk host never; the
    opener's listing holds the two instruction files alone, so the table shifts no id.
    """

    table, text, field = TABLES[table_format]
    companion = companion_over(host, tmp_path, stand_in, table, text.encode(), field)

    boundary = declared_on(companion)
    with boundary.positioned(WHERE):
        alpha = boundary.companion_field("run-alpha", None)
        beta = boundary.companion_field("run-beta", None)
        gamma = boundary.companion_field("run-gamma", None)
        planted = boundary.companion_field(PLANTED_KEY, None)
        again = boundary.companion_field("run-alpha", None)
        listed = sorted(companions.listing(boundary, part_of(companion), COMMIT, NAME))

    assert (alpha, beta, gamma, again) == (
        CompanionField("mathematics"),
        CompanionField("biology"),
        CompanionField(None),
        CompanionField("mathematics"),
    )
    assert (alpha.facts, gamma.facts) == ({}, {FIELD_ABSENT: 1})
    assert planted.text == PLANTED_VALUE
    assert listed == [ALPHA_PATH, BETA_PATH]
    assert len(declared.TABLES.by_key) == 1
    asked = [path for path, _ in stand_in.requests]
    expected = [] if host == "disk" else [TREE_PATH, f"/{REPOSITORY}/{COMMIT}/{table}"]
    assert asked == expected
    assert all(authorization is None for _, authorization in stand_in.requests)


@pytest.mark.parametrize(
    ("table_format", "data", "kind"),
    [
        ("csv", None, "missing"),
        ("csv", b"", EMPTY_TABLE),
        ("csv", b"run,domain\n", EMPTY_TABLE),
        ("jsonl", b"", EMPTY_TABLE),
        ("jsonl", b"\n\n", EMPTY_TABLE),
        (
            "csv",
            f'run,domain\n"{PLANTED_KEY},{PLANTED_VALUE}\n'.encode(),
            "malformed CSV",
        ),
        ("csv", csv_text(header=("id", "domain")).encode(), "no key column"),
        ("csv", csv_text(header=("run", "label")).encode(), "no value column"),
        ("csv", csv_text(header=("run", "run")).encode(), "a repeated column"),
        (
            "csv",
            f"run,domain\n{PLANTED_KEY}\n".encode(),
            "entry 1: a row of another width",
        ),
        ("csv", csv_text(rows=(ROWS[2], ROWS[2])).encode(), "entry 2: a duplicate key"),
        ("csv", ("\ufeff" + csv_text()).encode(), "a byte order mark"),
        ("csv", b"\xff\xfe" + PLANTED_KEY.encode(), "invalid UTF-8"),
        (
            "jsonl",
            f'{{"run": "{PLANTED_KEY}", "domain": "{PLANTED_VALUE}"\n'.encode(),
            "entry 1: json_invalid",
        ),
        ("jsonl", b"\xff" + PLANTED_KEY.encode(), "entry 1: json_invalid"),
        (
            "jsonl",
            (json.dumps([PLANTED_KEY, PLANTED_VALUE]) + "\n").encode(),
            "entry 1: an entry that is no object",
        ),
        ("jsonl", jsonl_text(key="id").encode(), "entry 1: no key column"),
        ("jsonl", jsonl_text(value="label").encode(), "entry 1: no value column"),
        (
            "jsonl",
            (json.dumps({"run": 7, "domain": PLANTED_VALUE}) + "\n").encode(),
            "entry 1: a key that is no text",
        ),
        (
            "jsonl",
            (json.dumps({"run": PLANTED_KEY, "domain": None}) + "\n").encode(),
            "entry 1: a value that is no text",
        ),
        (
            "jsonl",
            jsonl_text(rows=(ROWS[2], ROWS[2])).encode(),
            "entry 2: a duplicate key",
        ),
    ],
    ids=[
        "a table that is not there",
        "a csv table of no bytes",
        "a csv table of a header alone",
        "a json lines table of no bytes",
        "a json lines table of blank lines alone",
        "a csv table with a quote left open",
        "a csv header without the key column",
        "a csv header without the value column",
        "a csv header naming a column twice",
        "a csv row shorter than the header",
        "a csv table giving a key twice",
        "a csv table opening with a byte order mark",
        "a csv table that is no UTF-8",
        "a json lines entry that is no json",
        "a json lines entry that is no UTF-8",
        "a json lines entry that is an array",
        "a json lines entry without the key column",
        "a json lines entry without the value column",
        "a json lines entry whose key is a number",
        "a json lines entry whose value is null",
        "a json lines table giving a key twice",
    ],
)
def test_a_table_outside_its_contract_is_refused_by_the_table_s_position_and_the_kind(
    table_format: str,
    data: bytes | None,
    kind: str,
    stand_in: type[StandIn],
    tmp_path: Path,
) -> None:
    """Each broken table is one refusal naming the run's position, the table's position and the kind, the same object again at the next run, with the planted key and value in the table's bytes and in no line of the refusal or its traceback.

    A missing table is the boundary's own missing class, as an adapter that catches reads it; a
    table of no entry is empty under both formats alike, carrying nothing to plant.
    """

    table, _, field = TABLES[table_format]
    companion = companion_over("disk", tmp_path, stand_in, table, data, field)
    assert companion.field is not None
    written = Path(companion.field.repository, COMMIT, table)

    boundary = declared_on(companion)
    with boundary.positioned(WHERE), pytest.raises(RefusedError) as refused:
        boundary.companion_field("run-alpha", None)
    with boundary.positioned("group 0 row 2"), pytest.raises(RefusedError) as again:
        boundary.companion_field("run-beta", None)

    error = refused.value
    assert (error.kind, str(error)) == (
        f"companion table 1: {kind}",
        f"{WHERE}: companion table 1: {kind}",
    )
    assert again.value is error
    assert isinstance(error, MissingError) == (kind == "missing")
    said = "".join(traceback.format_exception(error))
    assert PLANTED_KEY not in said and PLANTED_VALUE not in said
    if data is None:
        assert not written.exists()
    elif kind != EMPTY_TABLE:
        held = written.read_bytes()
        assert PLANTED_KEY.encode() in held or PLANTED_VALUE.encode() in held
    assert stand_in.requests == []


def test_a_table_the_tree_does_not_list_is_refused_by_the_table_s_position_before_any_request(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """On the github host a table the tree does not list is refused as unlisted after the one tree request, the table's position before the kind, and the raw host is never asked for it."""

    unlisted = companion_over("github", tmp_path, stand_in, TABLE_CSV, None, FIELD_CSV)

    boundary = declared_on(unlisted)
    with boundary.positioned(WHERE), pytest.raises(RefusedError) as missing:
        boundary.companion_field("run-alpha", None)

    assert missing.value.kind == "companion table 1: not in the listing"
    assert isinstance(missing.value, MissingError)
    assert [path for path, _ in stand_in.requests] == [TREE_PATH]


def test_a_table_the_host_fails_is_refused_by_the_table_s_position_and_the_status(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """On the github host a table the host answers a status for is refused by the status after the policy's attempts, the table's position before it."""

    failing = companion_over(
        "github", tmp_path, stand_in, TABLE_CSV, csv_text().encode(), FIELD_CSV
    )
    stand_in.statuses = {TABLE_CSV: 500}

    boundary = declared_on(failing)
    with boundary.positioned(WHERE), pytest.raises(RefusedError) as failed:
        boundary.companion_field("run-alpha", None)

    assert failed.value.kind == "companion table 1: HTTP 500 after 2 attempt(s)"
    asked = [path for path, _ in stand_in.requests]
    assert asked.count(f"/{REPOSITORY}/{COMMIT}/{TABLE_CSV}") == 2


def test_a_table_the_tree_lists_as_a_link_is_refused_before_the_raw_host_is_asked(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """On the github host a table whose tree entry carries git's link mode is refused as a link by the table's position, the raw host never asked for its bytes, as the disk route refuses a link in the table's place."""

    linked = companion_over(
        "github", tmp_path, stand_in, TABLE_CSV, csv_text().encode(), FIELD_CSV
    )
    stand_in.modes = {TABLE_CSV: "120000"}

    boundary = declared_on(linked)
    with boundary.positioned(WHERE), pytest.raises(RefusedError) as refused:
        boundary.companion_field("run-alpha", None)

    assert refused.value.kind == "companion table 1: a link"
    assert [path for path, _ in stand_in.requests] == [TREE_PATH]


def test_a_table_declared_as_a_pattern_admits_no_other_file_and_is_refused_itself(
    tmp_path: Path,
) -> None:
    """The table's path is one path, never a pattern: a declaration spelling it with a wildcard admits no file it would match, and its own read is refused by the table's position as outside the companion's form.

    The refusal keeps the boundary's own class for a read outside the declaration.
    """

    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: csv_text()})
    pattern = {**FIELD_CSV, "table": "tables/*.csv"}
    companion = Companion(
        **{**disk_declaration(folder), "field": disk_field(folder, pattern)}
    )

    boundary = declared_on(companion)
    with boundary.positioned(WHERE), pytest.raises(OutsideDeclaredError) as other:
        boundary.companion_bytes(companion.field, COMMIT, TABLE_CSV)
    with boundary.positioned(WHERE), pytest.raises(RefusedError) as own:
        boundary.companion_field("run-alpha", None)

    assert other.value.kind == OUTSIDE_COMPANION_FORM
    assert own.value.kind == f"companion table 1: {OUTSIDE_COMPANION_FORM}"
    assert isinstance(own.value, OutsideDeclaredError)


def test_a_field_prep_the_registry_refuses_chains_no_input_into_the_traceback(
    tmp_path: Path,
) -> None:
    """A field prep refused where the registry declares it, through records.declared, names the place and the rule alone, and the planted table path is in no frame of the formatted traceback."""

    folder = written_folder(tmp_path)
    planted = {**FIELD_CSV, "table": f"{PLANTED_VALUE}/{{task}}.csv"}

    with pytest.raises(RefusalError) as refused:
        source_with(
            (), {**disk_declaration(folder), "field": disk_field(folder, planted)}
        )

    assert refused.value.problems() == [
        "companion.field.table: has a table path holding a placeholder"
    ]
    said = "".join(traceback.format_exception(refused.value))
    assert PLANTED_VALUE not in said


def test_a_declaration_without_the_prep_refuses_the_door_and_the_table_s_path_before_any_read(
    tmp_path: Path,
) -> None:
    """The door is a read of the declared part: a declaration without a field part refuses it, and a field part it does not carry through companion_bytes, as outside the declaration before any path is judged.

    A source without a companion refuses it the same. With the part declared the table's bytes
    read, and a refusal caches nothing.
    """

    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: csv_text()})
    bare = Companion(**disk_declaration(folder))
    with_field = Companion(
        **{**disk_declaration(folder), "field": disk_field(folder, FIELD_CSV)}
    )

    through_bare = declared_on(bare)
    with pytest.raises(OutsideDeclaredError) as undeclared:
        through_bare.companion_field("run-alpha", None)
    with pytest.raises(OutsideDeclaredError) as unadmitted:
        through_bare.companion_bytes(with_field.field, COMMIT, TABLE_CSV)
    with pytest.raises(OutsideDeclaredError) as alone:
        Boundary.of(source_with((), None)).companion_field("run-alpha", None)
    read = declared_on(with_field).companion_bytes(with_field.field, COMMIT, TABLE_CSV)

    assert (undeclared.value.kind, unadmitted.value.kind, alone.value.kind) == (
        OUTSIDE_DECLARED,
        OUTSIDE_DECLARED,
        OUTSIDE_DECLARED,
    )
    assert read == csv_text().encode()
    assert declared.TABLES.by_key == {}


def test_the_field_reads_at_the_revision_current_for_the_run_as_the_opener_does(
    tmp_path: Path,
) -> None:
    """Under the dated table a run's field comes from the table at the row current for its date, the opener's own row choice.

    Between the rows the first, at the second row's instant or after it the second; before the
    first row, or undated under a dated table, None with the fact counted. The contract's row
    choice agrees with the companion join's on every date, so the opener's commit and the
    field's are one; the one-row table over the same folder and commit shares the dated table's
    first read, as the listings do.
    """

    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: csv_text()})
    later_table = csv_text(rows=(("run-alpha", "physics"),))
    for tail, text in {**LATER_FILES, TABLE_CSV: later_table}.items():
        path = folder / LATER_COMMIT / tail
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    dated_part = {"host": "disk", "repository": str(folder), "revisions": DATED_ROWS}
    companion = Companion(
        opener={**dated_part, "prep": PREP},
        field={**dated_part, **FIELD_CSV},
    )
    one_row = Companion(
        **{**disk_declaration(folder), "field": disk_field(folder, FIELD_CSV)}
    )

    dated_table = declared_on(companion)
    with dated_table.positioned(WHERE):
        between = dated_table.companion_field("run-alpha", date(BETWEEN))
        at_second = dated_table.companion_field("run-alpha", date(AT_SECOND))
        after = dated_table.companion_field("run-alpha", date(AFTER))
        beta_later = dated_table.companion_field("run-beta", date(AFTER))
        before = dated_table.companion_field("run-alpha", date(BEFORE))
        undated = dated_table.companion_field("run-alpha", None)
    one_row_table = declared_on(one_row)
    with one_row_table.positioned(WHERE):
        served = one_row_table.companion_field("run-alpha", None)

    assert (between.text, at_second.text, after.text, served.text) == (
        "mathematics",
        "physics",
        "physics",
        "mathematics",
    )
    assert (beta_later, before, undated) == (
        CompanionField(None),
        CompanionField(None),
        CompanionField(None),
    )
    assert before.facts == {FIELD_ABSENT: 1}
    assert len(declared.TABLES.by_key) == 2
    opener = part_of(companion)
    assert [revision_at(opener, date(at)) for at in (BETWEEN, AT_SECOND, AFTER)] == [
        opener.revisions[0],
        opener.revisions[1],
        opener.revisions[1],
    ]
    assert revision_at(opener, date(BEFORE)) is None
    assert revision_at(part_of(one_row), None) == part_of(one_row).revisions[0]
    assert revision_at(opener, None) is None


def test_a_survey_s_run_of_reads_the_field_through_the_door_and_the_fact_rides_to_the_summary(
    tmp_path: Path,
) -> None:
    """Inside a worker, the survey reads the door through its own boundary under the run's source id and hands the field to the source's fielded rule.

    The text reaches the run, the fact reaches the run's summary and the funnel's tally, and
    the declared field is in the funnel.

    The opener's turns, commits and problems stand as the opener's own pins have them.
    """

    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: csv_text()})
    declaration = {**disk_declaration(folder), "field": disk_field(folder, FIELD_CSV)}
    source = replace(
        source_with((FileEntry(path=str(rows_file(tmp_path))),), declaration),
        fielded=fielded,
    )

    funnel = survey(
        Options(
            source=source,
            out=tmp_path / "out",
            code=CODE,
            tokenizer="words",
            workers=2,
        )
    )

    assert funnel.declared.companion is not None
    assert funnel.declared.companion.field == FieldFromRepository(
        **disk_field(folder, FIELD_CSV)
    )
    assert funnel.facts[FIELD_ABSENT] == 3
    lines = (
        (tmp_path / "out" / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    )
    summaries = {json.loads(line)["source_id"]: json.loads(line) for line in lines}
    assert {slug: summaries[f"run-{slug}"]["language"] for slug in RUNS} == {
        "alpha": "mathematics",
        "beta": "biology",
        "gamma": "unknown",
        "delta": "unknown",
        "epsilon": "unknown",
    }
    assert {slug: summaries[f"run-{slug}"].get("facts", {}) for slug in RUNS} == {
        "alpha": {},
        "beta": {},
        "gamma": {FIELD_ABSENT: 1},
        "delta": {FIELD_ABSENT: 1},
        "epsilon": {FIELD_ABSENT: 1},
    }
    assert {slug: summaries[f"run-{slug}"].get("companion") for slug in RUNS} == {
        "alpha": COMMIT,
        "beta": COMMIT,
        "gamma": None,
        "delta": None,
        "epsilon": None,
    }
    assert {slug: summaries[f"run-{slug}"]["problems"] for slug in RUNS} == {
        "alpha": [],
        "beta": [],
        "gamma": [companions.UNLISTED],
        "delta": [companions.OUTSIDE_FORM],
        "epsilon": [companions.NO_PATH],
    }
    assert {slug: summaries[f"run-{slug}"]["human_turns"] for slug in RUNS} == {
        "alpha": 1,
        "beta": 1,
        "gamma": 0,
        "delta": 0,
        "epsilon": 0,
    }


def test_a_field_the_fielded_rule_refuses_is_the_row_s_problem_by_kind_and_its_value_reaches_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fielded rule runs inside the worker's refusal handling, as run_of does: a pydantic error it raises over the table's value is the row's problem, the error's type alone, and the survey goes on.

    The table's value for alpha is the planted value, which the rule refuses; alpha stands as an
    unread run under the one kind, beta's field fills its slot, and the planted value is in no
    output file and no printed line, though the table on disk holds it.
    """

    table = csv_text(rows=(("run-alpha", PLANTED_VALUE), ("run-beta", "biology")))
    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: table})
    declaration = {**disk_declaration(folder), "field": disk_field(folder, FIELD_CSV)}
    source = replace(
        source_with((FileEntry(path=str(rows_file(tmp_path))),), declaration),
        fielded=validating_fielded,
    )
    out = tmp_path / "out"

    funnel = survey(
        Options(source=source, out=out, code=CODE, tokenizer="words", workers=2)
    )

    printed = capsys.readouterr()
    refused = f"{OUTSIDE_CONTRACT}: literal_error"
    lines = (out / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    summaries = {json.loads(line)["source_id"]: json.loads(line) for line in lines}
    assert funnel.problems[refused] == 1
    unread = [s for s in summaries.values() if s["task_kind"] == UNREAD_KIND]
    assert [s["problems"] for s in unread] == [[refused]]
    assert "run-alpha" not in summaries
    assert summaries["run-beta"]["language"] == "biology"
    written = "".join((out / name).read_text(encoding="utf-8") for name in OUTPUTS)
    assert PLANTED_VALUE not in written + printed.out + printed.err
    assert PLANTED_VALUE in (folder / COMMIT / TABLE_CSV).read_text(encoding="utf-8")


def test_a_per_run_domain_from_the_field_reads_through_the_seam_and_its_lacks_are_the_row_s_by_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fielded rule fills the run before the domain seam judges it, inside the worker's refusal handling.

    A per-run source whose domain is the companion's field reads each run with its domain, and
    what the field cannot give is the row's refusal by kind, never the survey's.

    Alpha's field names a table word and the run carries its domain; beta's field is a value the
    table lacks, so beta stands as an unread run under `domain outside the table`; gamma, delta
    and epsilon have no table row, so each stands as an unread run under `domain missing` with
    the fact `companion field absent` beside it. The planted value is in no output file and no
    printed line, though the table on disk holds it.
    """

    table = csv_text(rows=(("run-alpha", "quantum"), ("run-beta", PLANTED_VALUE)))
    folder = written_folder(tmp_path, {**FILES, TABLE_CSV: table})
    declaration = {**disk_declaration(folder), "field": disk_field(folder, FIELD_CSV)}
    source = replace(
        source_with((FileEntry(path=str(rows_file(tmp_path))),), declaration),
        fielded=domain_fielded,
        domain=PER_RUN,
    )
    out = tmp_path / "out"

    funnel = survey(
        Options(source=source, out=out, code=CODE, tokenizer="words", workers=2)
    )

    printed = capsys.readouterr()
    lines = (out / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    summaries = [json.loads(line) for line in lines]
    read = {s["source_id"]: s for s in summaries if s["task_kind"] != UNREAD_KIND}
    unread = sorted(
        (tuple(s["problems"]), s.get("domain"), s.get("facts", {}))
        for s in summaries
        if s["task_kind"] == UNREAD_KIND
    )
    assert funnel.problems == {DOMAIN_OUTSIDE_TABLE: 1, DOMAIN_MISSING: 3}
    assert funnel.facts[FIELD_ABSENT] == 3
    assert list(read) == ["run-alpha"]
    assert (read["run-alpha"]["domain"], read["run-alpha"].get("facts", {})) == (
        "physics",
        {},
    )
    assert unread == [
        ((DOMAIN_MISSING,), None, {FIELD_ABSENT: 1}),
        ((DOMAIN_MISSING,), None, {FIELD_ABSENT: 1}),
        ((DOMAIN_MISSING,), None, {FIELD_ABSENT: 1}),
        ((DOMAIN_OUTSIDE_TABLE,), None, {}),
    ]
    written = "".join((out / name).read_text(encoding="utf-8") for name in OUTPUTS)
    assert PLANTED_VALUE not in written + printed.out + printed.err
    assert PLANTED_VALUE in (folder / COMMIT / TABLE_CSV).read_text(encoding="utf-8")


@pytest.mark.parametrize("table_format", ["csv", "jsonl"])
def test_a_blank_cell_under_the_run_s_key_is_no_text_and_counts_the_absent_fact(
    table_format: str, stand_in: type[StandIn], tmp_path: Path
) -> None:
    """A row whose value cell is empty or whitespace alone gives the run no text, None with the absent fact as a missing row does, so no record ever carries a blank field; the row beside it reads as before."""

    blank = (("run-alpha", "   "), ("run-beta", "biology"))
    if table_format == "csv":
        table, data, field = TABLE_CSV, csv_text(rows=blank).encode(), FIELD_CSV
    else:
        table, data, field = TABLE_JSONL, jsonl_text(rows=blank).encode(), FIELD_JSONL
    companion = companion_over("disk", tmp_path, stand_in, table, data, field)

    boundary = declared_on(companion)
    with boundary.positioned(WHERE):
        alpha = boundary.companion_field("run-alpha", None)
        beta = boundary.companion_field("run-beta", None)

    assert (alpha, beta) == (CompanionField(None), CompanionField("biology"))
    assert alpha.facts == {FIELD_ABSENT: 1}

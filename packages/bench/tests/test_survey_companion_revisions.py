"""The companion's revisions: the command's printed part and the check's log reader, the dated table picking the last row not after the run's date, its instants compared as instants, and the template prep handing the row and the files to the opener.

The declared part is test_survey_companion_declared.py's and the host stand-in
test_survey_companion_host.py's.
"""

import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.sources_dir import committed
from helpers.survey_companion import (
    ALPHA_PATH,
    BETA_PATH,
    COMMIT,
    DATED_ROWS,
    FILES,
    LATER_COMMIT,
    LATER_FILES,
    NAME,
    PATH,
    PREP,
    REBUILT,
    REVISIONS,
    RUNS,
    StandIn,
    declared_on,
    disk_declaration,
    example_run,
    github_declaration,
    opened_by,
    part_of,
    repository_companion,
    source_with,
    taken,
    written_folder,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.companion import (
    Companion,
    CompanionRevision,
    FilePrep,
    RebuiltFrom,
    revision_at,
)
from thirdviewbench.contracts.survey.run import Message, Run, RunDate
from thirdviewbench.data.survey.cli import run_survey
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources.companion import CompanionError, with_companion
from thirdviewbench.data.survey.sources.declared import Boundary, OutsideDeclaredError
from thirdviewbench.data.survey.sources.records import LogError, Row, messages_of

# A sources directory with one source declaring a companion, for the command's own output: the adapter over a rows file, the registry declaring the stand-in by a path-shaped repository.
DIR_ADAPTER = '''"""An example source of three runs over one rows file, the companion path on each."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import Reader, Row, RowGroup, Source, agentic_source

NAME = "{name}"


def groups(boundary: Boundary, location: str, columns: Sequence[str]) -> list[RowGroup]:
    del boundary, columns
    lines = Path(location).read_text(encoding="utf-8").splitlines()
    return [RowGroup(location, index, 1, 0) for index in range(len(lines))]


def rows(boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None) -> Iterator[Row]:
    del boundary, columns
    if limit == 0:
        return
    yield json.loads(Path(group.location).read_text(encoding="utf-8").splitlines()[group.index])


def run_of(row: Row) -> Run:
    return Run(
        source=NAME,
        source_id=str(row["id"]),
        pillar="research",
        session_model="example/model-a",
        repository=None,
        task=str(row["task"]),
        task_kind=str(row["kind"]),
        language="unknown",
        verifiable=True,
        resolved=True,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(role="assistant", text="", tool_calls=[ToolCall(name="ls", arguments=None)], kind="assistant", provenance="recorded"),
            Message(role="tool", text="a.txt", tool_calls=[], kind="tool_result", provenance="recorded"),
            Message(role="assistant", text="Final report: one file.", tool_calls=[], kind="assistant", provenance="recorded"),
        ],
        companion_path=str(row["path"]),
    )


SOURCE = Source(
    name=NAME,
    record=agentic_source("research", "research", "https://example.com/dir", "Apache-2.0", "private"),
    entries=(FileEntry(path="{rows}"),),
    columns=("id", "task", "kind", "path"),
    reader=Reader(groups=groups, rows=rows),
    version="1",
    run_of=run_of,
    grading="pass_fail",
    opener_place="companion",
    domain="ml",
)
'''


DIR_REGISTRY = '''"""An example private registry declaring the companion on its one source."""

from thirdviewbench.data.survey.sources.records import declared, registered

from .research import {module}

NAME = "{registry}"

BLOCKS = {{
    "research": (
        declared(
            {module}.SOURCE,
            companion={{
                "opener": {{
                    "host": "disk",
                    "repository": "{repository}",
                    "revisions": [{{"since": None, "commit": "{commit}"}}],
                    "prep": {prep},
                }}
            }},
        ),
    ),
}}

SOURCES = registered(BLOCKS)
'''


def written_dir(root: Path, repository: Path) -> tuple[Path, str]:
    """A sources directory under the root whose one source declares the companion at the repository folder, committed as a clean clone of its own since the command pins it. Returns the directory and the source's name."""

    folder = root / "example-companion-dir"
    (folder / "research").mkdir(parents=True)
    rows_path = folder / "rows.jsonl"
    rows_path.write_text(
        "".join(
            json.dumps({"id": f"run-{slug}", "task": slug, "kind": kind, "path": tail})
            + "\n"
            for slug, (kind, tail) in RUNS.items()
            if tail is not None
        ),
        encoding="utf-8",
    )
    (folder / "research" / "example_dir_companion.py").write_text(
        DIR_ADAPTER.format(name="example-dir-companion", rows=rows_path),
        encoding="utf-8",
    )
    (folder / "registry.py").write_text(
        DIR_REGISTRY.format(
            module="example_dir_companion",
            registry="example-companion-dir",
            repository=repository,
            commit=COMMIT,
            prep=PREP,
        ),
        encoding="utf-8",
    )
    (folder / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    committed(folder, "root")

    return folder, "example-dir-companion"


def test_the_command_prints_the_declared_part_by_kind_and_count_never_the_companion_s_repository(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The survey and the refilter print the funnel; the declared part's values, the companion's repository a path among them, stay in the saved funnel and reach neither stream, where the declared part stands by kind and count."""

    repository = written_folder(tmp_path)
    folder, name = written_dir(tmp_path, repository)
    out = tmp_path / "out"
    parser = build_parser()
    common = [
        "survey",
        name,
        "--sources-dir",
        str(folder),
        "--out",
        str(out),
        "--tokenizer",
        "words",
        "--workers",
        "1",
    ]

    run_survey(parser.parse_args(common))
    surveyed = capsys.readouterr()
    run_survey(parser.parse_args([*common, "--refilter"]))
    refiltered = capsys.readouterr()

    saved = json.loads((out / "funnel.json").read_text(encoding="utf-8"))
    assert saved["declared"]["companion"]["opener"]["repository"] == str(repository)
    for streams in (surveyed, refiltered):
        assert str(repository) not in streams.out + streams.err
        assert "companion" not in streams.err
        printed = json.loads(streams.out)
        assert printed["declared"] == {
            "subsets": 0,
            "field_filters": 0,
            "skip_files": 0,
            "model": 0,
            "companion": 1,
        }
        assert printed["runs_in"] == saved["runs_in"]


def test_the_check_s_log_reader_names_a_listed_reason_by_place_and_sentence() -> None:
    """A stored line refused by a rule of the message's contract would read as a bare value_error through the check's log reader: it names the place and the listed sentence, as the renderer does elsewhere.

    Pinned for the rebuilt word on another kind, for a kind against its role, and for a rebuilt
    assistant turn outside the closing place, the run's rule read over the lines together.
    """

    rebuilt = b'{"role":"system","text":"x","tool_calls":[],"kind":"system","provenance":"rebuilt"}\n'
    against = b'{"role":"tool","text":"x","tool_calls":[],"kind":"human","provenance":"recorded"}\n'
    misplaced = (
        b'{"role":"assistant","text":"x","tool_calls":[],"kind":"assistant","provenance":"rebuilt"}\n'
        b'{"role":"user","text":"x","tool_calls":[],"kind":"human","provenance":"recorded"}\n'
    )

    with pytest.raises(
        LogError,
        match=re.escape(
            "line 1: provenance: is rebuilt outside the opening human turn and the closing assistant turn"
        ),
    ):
        messages_of(misplaced)

    with pytest.raises(
        LogError,
        match=re.escape(
            "line 1: provenance: is rebuilt on a turn whose kind is neither human nor assistant"
        ),
    ):
        messages_of(rebuilt)

    with pytest.raises(
        LogError, match=re.escape("line 1: kind: is no kind of the message's role")
    ):
        messages_of(against)


def test_the_listing_refuses_an_id_form_that_renders_one_id_for_two_positions() -> None:
    """The second net under the grammar: over the actual listing, a form that gives two positions one id is refused by place and kind with the positions as numbers, before any turn is rebuilt.

    A form of the grammar passes a ten-file listing whole.
    """

    index = {
        f"tasks/DNA/t{n:02d}/instruction.md": companions.Entry(
            f"tasks/DNA/t{n:02d}/instruction.md", n
        )
        for n in range(1, 11)
    }
    cut = FilePrep.model_construct(
        kind="file",
        path=PATH,
        strip_leading_comment=True,
        replaced="package",
        id_form="T{position:<03d}",
    )
    narrow = FilePrep(
        kind="file",
        path=PATH,
        strip_leading_comment=True,
        replaced="package",
        id_form="T{position:01d}",
    )

    with pytest.raises(
        CompanionError,
        match=re.escape(
            f"{NAME}: companion.opener.prep.id_form: renders one id for positions 1 and 10"
        ),
    ):
        companions.distinct_ids(index, cut, NAME)

    companions.distinct_ids(index, narrow, NAME)
    assert companions.prepared("package", 10, narrow) == "T10"


@pytest.mark.usefixtures("fresh_listings")
def test_an_empty_instruction_is_refused_by_position_and_kind_never_an_empty_turn(
    tmp_path: Path,
) -> None:
    """A listed file whose prepared text is blank would open the run with an empty human turn: it is refused by the row's position and the kind, naming no path and no slug; a missing or unread file stays the counted problem the companion rules."""

    folder = written_folder(
        tmp_path, {**FILES, "tasks/DNA/alpha/instruction.md": "<!-- canary -->\n\n"}
    )
    companion = Companion(**disk_declaration(folder))

    with (
        pytest.raises(
            CompanionError,
            match=f"^{re.escape(f'{NAME}: group 0 row 1: companion prompt is empty')}$",
        ),
    ):
        opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")

    opened, _ = opened_by(example_run("gamma"), companion, "companion", "group 0 row 3")
    assert opened.problems == (companions.UNLISTED,)


@pytest.mark.usefixtures("fresh_listings")
def test_a_path_outside_the_form_or_a_commit_outside_the_table_is_refused_before_any_request(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """The companion doors read the boundary's own declared companion and nothing else, so a companion other than the declared one cannot be asked for.

    A path that is no one spelling fitting the form, a commit outside the table, or a source
    without a companion reaches neither the host nor the disk.
    """

    on_host = declared_on(github_declaration())
    on_disk = declared_on(Companion(**disk_declaration(written_folder(tmp_path))))

    for boundary in (on_host, on_disk):
        part = boundary.repository_opener
        assert part is not None
        with pytest.raises(OutsideDeclaredError):
            boundary.companion_bytes(part, COMMIT, "tasks/DNA/../alpha/instruction.md")
        with pytest.raises(OutsideDeclaredError):
            boundary.companion_bytes(part, COMMIT, "notes/README.md")
        with pytest.raises(OutsideDeclaredError):
            boundary.companion_entries(part, LATER_COMMIT)
    with pytest.raises(OutsideDeclaredError):
        Boundary.of(source_with((), None)).companion_entries(part, COMMIT)

    assert stand_in.requests == []


def dated(run: Run, at: str | None) -> Run:
    """The run dated at the instant, or undated."""

    date = None if at is None else RunDate(at=at, kind="event timestamp")

    return run.model_copy(update={"dated": date})


def two_revisions(root: Path) -> Path:
    """The hand-written companion folder with both revisions under their commits."""

    folder = written_folder(root)
    for tail, text in LATER_FILES.items():
        path = folder / LATER_COMMIT / tail
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    return folder


@pytest.mark.usefixtures("fresh_listings")
def test_the_dated_table_picks_the_last_row_not_after_the_run_s_date_and_a_run_outside_it_carries_the_problem(
    tmp_path: Path,
) -> None:
    """The run's row is the last one not after its date, and a run outside the table carries the problem.

    A run between the rows takes the first, one at the second row's instant or after takes the
    second, each rebuilt from that revision's file with its commit recorded; a run before the first
    row carries the problem and keeps its messages; a run of no date is served by a one-row table
    alone and carries the problem under two.
    """

    folder = two_revisions(tmp_path)
    companion = repository_companion(
        host="disk", repository=str(folder), revisions=DATED_ROWS, prep=PREP
    )
    one_row = Companion(**disk_declaration(folder))
    alpha = example_run("alpha")

    between, first = opened_by(
        dated(alpha, "2026-03-01T00:00:00Z"),
        companion,
        "companion",
        "group 0 row 1",
    )
    at_row, second = opened_by(
        dated(alpha, "2026-06-01T00:00:00Z"),
        companion,
        "companion",
        "group 0 row 1",
    )
    after, third = opened_by(
        dated(alpha, "2026-12-31T23:59:59Z"),
        companion,
        "companion",
        "group 0 row 1",
    )
    before, none = opened_by(
        dated(alpha, "2025-01-01T00:00:00Z"),
        companion,
        "companion",
        "group 0 row 1",
    )
    undated, no_row = opened_by(
        dated(alpha, None), companion, "companion", "group 0 row 1"
    )
    served, only = opened_by(dated(alpha, None), one_row, "companion", "group 0 row 1")

    assert (between.messages[0].text, first) == (REBUILT["alpha"], COMMIT)
    assert (at_row.messages[0].text, second) == ("Solve T001 again.\n", LATER_COMMIT)
    assert (after.messages[0].text, third) == ("Solve T001 again.\n", LATER_COMMIT)
    assert (before.messages, before.problems, none) == (
        alpha.messages,
        (companions.BEFORE_FIRST,),
        None,
    )
    assert (undated.messages, undated.problems, no_row) == (
        alpha.messages,
        (companions.UNDATED,),
        None,
    )
    assert (served.messages[0].text, only) == (REBUILT["alpha"], COMMIT)


@pytest.mark.usefixtures("fresh_listings")
def test_a_run_already_opening_with_a_recorded_human_turn_keeps_it_and_gets_no_rebuilt_one(
    tmp_path: Path,
) -> None:
    """The logged opener is the recorded truth: the companion builds nothing over it, records no commit, and a system turn before it changes nothing."""

    folder = written_folder(tmp_path)
    companion = Companion(**disk_declaration(folder))
    logged = Message(
        role="user",
        text="the logged prompt",
        tool_calls=[],
        kind="human",
        provenance="recorded",
    )
    system = Message(
        role="system",
        text="a system prompt",
        tool_calls=[],
        kind="system",
        provenance="recorded",
    )
    alpha = example_run("alpha")
    opening = alpha.model_copy(update={"messages": [logged, *alpha.messages]})
    after_system = alpha.model_copy(
        update={"messages": [system, logged, *alpha.messages]}
    )

    kept, commit = opened_by(opening, companion, "companion", "group 0 row 1")
    kept_too, commit_too = opened_by(
        after_system, companion, "companion", "group 0 row 1"
    )
    rebuilt, built = opened_by(alpha, companion, "companion", "group 0 row 1")

    assert (kept, commit) == (opening, None)
    assert (kept_too, commit_too) == (after_system, None)
    assert (rebuilt.messages[0].provenance, built) == ("rebuilt", COMMIT)


# A template prep's hand-written repository: the template, and under each task folder the file the opener reads and one it probes.
TEMPLATE_FILES = {
    "templates/prompt.txt": "Do {task} with {thing}.",
    "tasks/alpha/thing.txt": "care\n",
    "tasks/alpha/extra.json": "{}",
    "tasks/beta/thing.txt": "speed\n",
    "notes/README.md": "not read\n",
}


TEMPLATE_PREP = {
    "kind": "template",
    "template": "templates/prompt.txt",
    "folder": "tasks/{task}",
    "reads": ["thing.txt", "extra.json"],
}


def template_opener(row: Row, files: companions.Files) -> str:
    """A stand-in fill rule: the template over the row's task and the folder's file, a word more where the probe finds the extra file."""

    task = str(row["task"])
    text = files.text("templates/prompt.txt")
    text = text.replace("{task}", task)
    text = text.replace("{thing}", files.text(f"tasks/{task}/thing.txt").strip())
    if files.has(f"tasks/{task}/extra.json"):
        text += " extra"

    return text


def refusing_opener(row: Row, files: companions.Files) -> str:
    """A stand-in fill rule that refuses by a kind of its own, the planted sentence never in it."""

    del row, files
    raise companions.refusal("a kind the rule names")


def outside_opener(row: Row, files: companions.Files) -> str:
    """A stand-in fill rule reading a file outside the prep's forms."""

    del row

    return files.text("notes/README.md")


def worded_opener(row: Row, files: companions.Files) -> str:
    """A stand-in fill rule whose instruction opens like a problem's name: the turn's text all the same."""

    del row, files

    return f"{companions.UNREAD}: the instruction's own words"


@pytest.mark.usefixtures("fresh_listings")
def test_the_template_prep_hands_the_row_and_the_revision_s_files_to_the_source_s_opener(
    tmp_path: Path,
) -> None:
    """The opener's text is the opening human turn, with the word rebuilt and the revision's commit recorded.

    The folder's files are read through the boundary and probed from the listing; a refusal the
    opener raises is the run's problem by kind; a file outside the forms is unlisted to the opener;
    an instruction whose words open like a problem's name stays the turn's text, since a problem
    is its own type; a source without an opener is the declaration's own fault.
    """

    folder = written_folder(tmp_path, TEMPLATE_FILES)
    companion = repository_companion(
        host="disk", repository=str(folder), revisions=REVISIONS, prep=TEMPLATE_PREP
    )
    alpha = example_run("alpha")
    row: Row = {"id": "run-alpha", "task": "alpha", "kind": "DNA", "path": None}

    def joined(opener: object) -> tuple[Run, RebuiltFrom | None]:
        source = replace(source_with((), companion), opener=opener)
        return taken(
            with_companion(alpha, row, source, Boundary.of(source), "group 0 row 1")
        )

    opened, commit = joined(template_opener)
    beta, _ = joined(
        lambda given, files: template_opener({**given, "task": "beta"}, files)
    )
    refused, none = joined(refusing_opener)
    outside, still_none = joined(outside_opener)
    worded, worded_commit = joined(worded_opener)

    assert (opened.messages[0].text, opened.messages[0].provenance, commit) == (
        "Do alpha with care. extra",
        "rebuilt",
        COMMIT,
    )
    assert beta.messages[0].text == "Do beta with speed."
    assert (refused.problems, none) == (
        (f"{companions.UNREAD}: a kind the rule names",),
        None,
    )
    assert (outside.problems, still_none) == (
        (f"{companions.UNREAD}: {companions.UNLISTED}",),
        None,
    )
    assert str(folder) not in " ".join([*refused.problems, *outside.problems])
    assert (worded.messages[0].text, worded.problems, worded_commit) == (
        f"{companions.UNREAD}: the instruction's own words",
        (),
        COMMIT,
    )
    with (
        pytest.raises(CompanionError, match=f"^{NAME}: {companions.NO_OPENER}$"),
    ):
        no_opener = source_with((), companion)
        with_companion(alpha, row, no_opener, Boundary.of(no_opener), "group 0 row 1")


@pytest.mark.usefixtures("fresh_listings")
def test_the_listing_is_kept_per_prep_so_two_preps_over_one_revision_never_share_it(
    tmp_path: Path,
) -> None:
    """Two declarations over one repository and commit with different forms list different files: the second never reads the first's listing from the cache, and the key names the forms."""

    folder = written_folder(tmp_path, {**FILES, **TEMPLATE_FILES})
    by_file = repository_companion(
        host="disk", repository=str(folder), revisions=REVISIONS, prep=PREP
    )
    by_template = repository_companion(
        host="disk", repository=str(folder), revisions=REVISIONS, prep=TEMPLATE_PREP
    )

    files = sorted(
        companions.listing(declared_on(by_file), part_of(by_file), COMMIT, NAME)
    )
    templated = sorted(
        companions.listing(declared_on(by_template), part_of(by_template), COMMIT, NAME)
    )

    assert files == [ALPHA_PATH, BETA_PATH]
    assert templated == [
        "tasks/alpha/extra.json",
        "tasks/alpha/thing.txt",
        "tasks/beta/thing.txt",
        "templates/prompt.txt",
    ]
    assert len(companions.LISTINGS.by_key) == 2
    assert {key[3] for key in companions.LISTINGS.by_key} == {
        (PATH,),
        ("templates/prompt.txt", "tasks/{task}/*"),
    }


@pytest.mark.usefixtures("fresh_listings")
def test_a_revision_folder_that_is_a_link_is_refused_before_any_scan(
    tmp_path: Path,
) -> None:
    """The revision's folder on disk under the no-link rule the file read applies: a link in its place refuses the listing by kind, and the run carries the problem without a path."""

    folder = written_folder(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    (folder / COMMIT).rename(elsewhere)
    (folder / COMMIT).symlink_to(elsewhere, target_is_directory=True)
    companion = Companion(**disk_declaration(folder))

    opened, commit = opened_by(
        example_run("alpha"), companion, "companion", "group 0 row 1"
    )

    assert (opened.problems, commit) == ((f"{companions.UNREAD}: a link",), None)
    assert str(elsewhere) not in " ".join(opened.problems)


@pytest.mark.usefixtures("fresh_listings")
def test_an_undated_run_takes_a_solitary_revision_only_when_it_is_dateless(
    tmp_path: Path,
) -> None:
    """A one-row table with a date serves no undated run: the run carries the undated problem, as under several rows; a dateless one-row table serves it."""

    folder = written_folder(tmp_path)
    dated_row = repository_companion(
        host="disk",
        repository=str(folder),
        revisions=[{"since": "2026-01-01T00:00:00Z", "commit": COMMIT}],
        prep=PREP,
    )
    alpha = dated(example_run("alpha"), None)

    held, none = opened_by(alpha, dated_row, "companion", "group 0 row 1")

    assert (held.messages, held.problems, none) == (
        alpha.messages,
        (companions.UNDATED,),
        None,
    )


def test_the_table_s_instants_compare_as_instants_not_as_text() -> None:
    """The table's rows compare as instants, the fraction whole, and the row choice reads the same instants.

    A row at an offset earlier than Z follows one written in Z; a fractional second is later than
    the whole one, beyond the microsecond too; the calendar's first and last days at an offset,
    which no conversion to UTC holds, order and choose as instants; a thirtieth of February is
    refused by the sessions stamp's own type.
    """

    rows = [
        {"since": "2026-01-01T00:00:00Z", "commit": COMMIT},
        {"since": "2026-01-01T02:00:00+02:00", "commit": "2" * 40},
        {"since": "2026-01-01T00:00:00.500Z", "commit": "3" * 40},
    ]
    companion = repository_companion(
        host="disk", repository="x", revisions=rows, prep=PREP
    )

    chosen = revision_at(
        part_of(companion),
        RunDate(at="2026-01-01T00:00:00.250Z", kind="event timestamp"),
    )

    assert isinstance(chosen, CompanionRevision)
    assert chosen.commit == "2" * 40
    fine = repository_companion(
        host="disk",
        repository="x",
        revisions=[
            {"since": "2026-01-01T00:00:00Z", "commit": COMMIT},
            {"since": "2026-01-01T00:00:00.0000001Z", "commit": "4" * 40},
        ],
        prep=PREP,
    )
    at_whole = revision_at(
        part_of(fine), RunDate(at="2026-01-01T00:00:00Z", kind="event timestamp")
    )
    past_it = revision_at(
        part_of(fine),
        RunDate(at="2026-01-01T00:00:00.0000002Z", kind="event timestamp"),
    )
    assert isinstance(at_whole, CompanionRevision)
    assert isinstance(past_it, CompanionRevision)
    assert (at_whole.commit, past_it.commit) == (COMMIT, "4" * 40)
    ends = [
        {"since": "0001-01-01T00:00:00+00:01", "commit": COMMIT},
        {"since": "9999-12-31T23:59:59-01:00", "commit": "5" * 40},
    ]
    declared_ends = source_with(
        (),
        {
            "opener": {
                "host": "disk",
                "repository": "x",
                "revisions": ends,
                "prep": PREP,
            }
        },
    )
    assert declared_ends.companion is not None
    first_day = revision_at(
        part_of(declared_ends.companion),
        RunDate(at="0001-01-01T00:00:00Z", kind="event timestamp"),
    )
    last_day = revision_at(
        part_of(declared_ends.companion),
        RunDate(at="9999-12-31T23:59:59-01:00", kind="event timestamp"),
    )
    assert isinstance(first_day, CompanionRevision)
    assert isinstance(last_day, CompanionRevision)
    assert (first_day.commit, last_day.commit) == (COMMIT, "5" * 40)
    with pytest.raises(RefusalError) as ends_descending:
        source_with(
            (),
            {
                "opener": {
                    "host": "disk",
                    "repository": "x",
                    "revisions": list(reversed(ends)),
                    "prep": PREP,
                }
            },
        )
    assert ends_descending.value.problems() == [
        "companion.opener.disk.revisions.1: has a row earlier than the one before it"
    ]
    with pytest.raises(RefusalError) as descending:
        source_with(
            (),
            {
                "opener": {
                    "host": "disk",
                    "repository": "x",
                    "revisions": [
                        {"since": "2026-01-01T00:00:00.0000002Z", "commit": COMMIT},
                        {"since": "2026-01-01T00:00:00.0000001Z", "commit": "4" * 40},
                    ],
                    "prep": PREP,
                }
            },
        )
    assert descending.value.problems() == [
        "companion.opener.disk.revisions.1: has a row earlier than the one before it"
    ]
    with pytest.raises(RefusalError) as refused:
        source_with(
            (),
            {
                "opener": {
                    "host": "disk",
                    "repository": "x",
                    "revisions": [{"since": "2026-02-30T00:00:00Z", "commit": COMMIT}],
                    "prep": PREP,
                }
            },
        )
    assert refused.value.problems() == [
        "companion.opener.disk.revisions.0.since: is no ISO 8601 timestamp"
    ]

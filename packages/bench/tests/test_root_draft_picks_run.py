"""The drafting pipeline over a survey's picks, the run itself: what it writes and reports, its problems, its command line, the call cap and the worker's traffic, with no call paid and nothing leaving the machine.

The example issues' pinned survey and hand-written rows go through the helpers' disk route and the stand-ins
for the two calls and the worker that post. A resume over changed picks is test_root_draft_picks_resume.py's
and the records file's write path test_root_draft_picks_write.py's; the picks over other pinned sources are
test_root_draft_picks_sources.py's, and the --sessions-only pins test_root_draft_sessions_only.py's, over
the same helpers.
"""

import json
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.audit import RETRY
from helpers.endpoint import KEY_VARIABLE
from helpers.picks import (
    COUNT_LINE,
    HAY_RUN_1,
    HAY_RUN_2,
    HAYSTACK_1,
    HAYSTACK_2,
    LICENSE,
    LICENSE_HASH,
    MAX_CALLS,
    ONE_AND_TWO,
    PLAN_LINE,
    REPO_HASHES,
    RUN_1,
    RUN_2,
    SOURCE,
    TASK_HASHES,
    UPSTREAM_1,
    UPSTREAM_2,
    argv_of,
    picked_lines,
    picks_input,
    picks_options,
    rewritten,
    rows_path,
    surveyed,
    unreadable_row,
)
from helpers.root_build import PROMPT
from helpers.root_draft import (
    EXPECTED_REPORT,
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOGS,
    LOGS_FLAGS,
    PICKS_MODELS_ARGV,
    asked,
    dropped_of,
    identified,
    options,
    query,
    records_of,
    score_request,
    scripted,
)
from helpers.root_draft_picks import CONTROL_CALLS
from helpers.survey import DATA as SURVEY_DATA
from helpers.survey import HUB_REPOSITORY, ISSUES
from pydantic import ValidationError

from thirdviewbench.arguments import GivenFile, GivenFolder, Resolved
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import BuildRecord, Picked
from thirdviewbench.contracts.refusal import Given, RefusalError
from thirdviewbench.contracts.store import SESSIONS_FILE
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.hub import DiskFiles, HubCommit
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.build.build.build import write
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.input import PicksInput, entries_at, named_source
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.build.draft.records import (
    READ_BACK,
    PicksReport,
    PicksSettings,
    PickTally,
    RefusedSession,
    Report,
    Settings,
)
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.build.text.truncation import REFERENCE
from thirdviewbench.data.store import SESSIONS_TABLE, read_rows
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import parquet
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    session_bytes,
)
from thirdviewbench.data.survey.sources.registry import SOURCES


def without_row(path: Path, source_id: str) -> None:
    """The staged rows without the run's row, so its pick is not found at the revision."""

    rewritten(path, source_id, lambda _: None)


def with_other_words(path: Path, source_id: str) -> None:
    """The run's row with its first assistant message changed, so its session's bytes changed since the survey."""

    rewritten(path, source_id, reworded)


def reworded(row: Row) -> Row:
    """The row with its trajectory's first assistant message a word longer."""

    trajectory = json.loads(str(row["trajectory"]))
    events = list(trajectory["events"])
    first = next(i for i, e in enumerate(events) if e["type"] == "assistant_message")
    events[first] = {**events[first], "content": events[first]["content"] + " changed"}

    return {**row, "trajectory": json.dumps({**trajectory, "events": events})}


def swapped_ids(path: Path, one: str, other: str) -> None:
    """The staged rows with two runs' source ids exchanged, each row's content under the other's id."""

    exchanged = {one: other, other: one}
    rows = [
        {
            **row,
            "trajectory_id": exchanged.get(row["trajectory_id"], row["trajectory_id"]),
        }
        for row in pq.read_table(path).to_pylist()
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def noisy_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """The parquet reader's groups with a notice on stderr first naming the location, as a reader may say one: the picks door holds the notice and says it by place and count alone."""

    print(f"notice: reading {location} under planted-path", file=sys.stderr)

    return parquet.READER.groups(boundary, location, columns)


def noisy_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows with a notice on stderr naming the location said when the iterator is made, before any row is pulled, as an eager reader may say one: the picks door holds that notice too."""

    print(f"notice: reading {group.location} under planted-path", file=sys.stderr)

    return parquet.READER.rows(boundary, group, columns, limit)


def test_a_run_over_the_picks_writes_one_record_per_pick_in_the_writers_shape(
    tmp_path: Path,
) -> None:
    """Every written line is a BuildRecord with the source block as the registry and license file state it, the session key, the session model, the tier facts and the provenance block, a trajectory on a trajectory pick's line and none on a haystack pick's.

    Its messages hash to the summary's run id, which is the scrub the survey applied; the lines
    come in the rows' order.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out)
    report = draft(given)

    records = records_of(out)
    assert (report.kept, report.stacked) == (
        [UPSTREAM_1, UPSTREAM_2],
        [HAYSTACK_1, HAYSTACK_2],
    )
    assert [record.source_id for record in records] == [
        HAYSTACK_1,
        UPSTREAM_1,
        HAYSTACK_2,
        UPSTREAM_2,
    ]
    assert [record.session_model for record in records] == [
        "example-model-a",
        "example-model-b",
        "example-model-a",
        "example-model-c",
    ]
    source = given.picks.sources[SOURCE]
    assert [record.source for record in records] == [named_source(source, LICENSE)] * 4
    assert [session_id_of(session_bytes(r.messages)) for r in records] == [
        HAY_RUN_1,
        RUN_1,
        HAY_RUN_2,
        RUN_2,
    ]
    assert [
        session_id_of(session_bytes(r.messages))
        for r in records
        if r.trajectory is not None
    ] == [RUN_1, RUN_2]
    assert [r.picked for r in records] == [
        Picked(
            source=SOURCE,
            raw_session_sha256=HAY_RUN_1,
            task_sha256=TASK_HASHES[HAYSTACK_1],
            repo_sha256=REPO_HASHES[HAYSTACK_1],
            session_model="example-model-a",
            source_id=HAYSTACK_1,
            kind="haystack",
            revision=DiskFiles(),
        ),
        Picked(
            source=SOURCE,
            raw_session_sha256=RUN_1,
            task_sha256=TASK_HASHES[UPSTREAM_1],
            repo_sha256=REPO_HASHES[UPSTREAM_1],
            session_model="example-model-b",
            source_id=UPSTREAM_1,
            kind="trajectory",
            revision=DiskFiles(),
        ),
        Picked(
            source=SOURCE,
            raw_session_sha256=HAY_RUN_2,
            task_sha256=TASK_HASHES[HAYSTACK_2],
            repo_sha256=REPO_HASHES[HAYSTACK_2],
            session_model="example-model-a",
            source_id=HAYSTACK_2,
            kind="haystack",
            revision=DiskFiles(),
        ),
        Picked(
            source=SOURCE,
            raw_session_sha256=RUN_2,
            task_sha256=TASK_HASHES[UPSTREAM_2],
            repo_sha256=REPO_HASHES[UPSTREAM_2],
            session_model="example-model-c",
            source_id=UPSTREAM_2,
            kind="trajectory",
            revision=DiskFiles(),
        ),
    ]
    assert all(r.tier == records[0].tier for r in records)
    assert all(len(r.trajectory.queries) == 5 for r in records if r.trajectory)


def test_the_report_counts_the_picks_and_its_settings_name_the_source_the_revision_and_the_license(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report's picks block carries the lines, the problems and the picks per kind with the caps echoed, its settings the source, the revision and the license by hash, and stderr says the plan before the estimate and the count line last."""

    out = tmp_path / "records.jsonl"
    report = draft(picks_options(tmp_path, out))

    assert report.picks == PicksReport(
        trajectories=PickTally(picks=2, lines=2, problems=0),
        haystack=PickTally(picks=2, lines=2, problems=0),
        caps=ShortlistCaps(trajectories=500, haystack=200),
        sessions_only=False,
        redone=0,
        unread=None,
    )
    assert report.settings.picks == PicksSettings(
        source=identified(SOURCE),
        revision=DiskFiles(),
        license=LICENSE_HASH,
        sources_dirs=[],
        atif_index=None,
    )
    assert report.settings.max_calls == MAX_CALLS
    assert report.stacked == [HAYSTACK_1, HAYSTACK_2]
    err = capsys.readouterr().err
    assert picked_lines(err) == [PLAN_LINE.rstrip("\n"), COUNT_LINE.rstrip("\n")]
    assert (
        err.index("plan: source")
        < err.index("estimate:")
        < err.index("picks: trajectories")
    )


def test_a_pick_absent_from_the_rows_and_one_changed_are_problems_by_run_id_and_the_run_continues(
    tmp_path: Path,
) -> None:
    """A pick whose row is gone at the revision, and one whose session's bytes changed since the survey, are each refused at the door by the pick's run id and reason.

    The other picks are written, and the end adds up: one line and one problem against two picks
    of each list.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out)
    rows = rows_path(given.picks.sources[SOURCE])
    without_row(rows, UPSTREAM_2)
    with_other_words(rows, HAYSTACK_1)

    report = draft(given)

    assert (report.kept, report.stacked) == ([UPSTREAM_1], [HAYSTACK_2])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_2),
            reason="not found at the revision",
            raw_session_sha256=RUN_2,
            pick="trajectory",
        ),
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="changed since the survey",
            raw_session_sha256=HAY_RUN_1,
            pick="haystack",
        ),
    ]
    assert report.picks is not None
    assert (report.picks.trajectories, report.picks.haystack) == (
        PickTally(picks=2, lines=1, problems=1),
        PickTally(picks=2, lines=1, problems=1),
    )


def test_a_row_the_adapter_refuses_is_said_by_its_place_and_the_pick_ends_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A row the adapter raises on, its trajectory no JSON, is said by the location's and the row group's position and never by the adapter's words or the row's text, the walk goes on, and the pick it held is not found at the revision."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out)
    unreadable_row(rows_path(given.picks.sources[SOURCE]), UPSTREAM_2)

    report = draft(given)

    err = capsys.readouterr().err
    assert (report.kept, report.stacked) == ([UPSTREAM_1], [HAYSTACK_1, HAYSTACK_2])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_2),
            reason="not found at the revision",
            raw_session_sha256=RUN_2,
            pick="trajectory",
        )
    ]
    assert re.search(
        r"picks: location 1 of 1: row group \d+: a row the adapter refused", err
    )
    assert "session refused, 1 of 1: not found at the revision" in err
    assert "planted" not in err


def test_haystack_picks_are_written_as_rows_without_a_trajectory_and_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the caps one and two the shortlist holds one trajectory and two haystack picks, the second trajectory pick among the haystack now: the haystack picks become lines with no trajectory and no drafting.

    Every request the draft stand-in saw names the one drafted session, and the count line adds
    the two up.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})

    report = draft(picks_options(tmp_path, out, caps=ONE_AND_TWO))

    records = records_of(out)
    assert (report.kept, report.stacked) == ([UPSTREAM_1], [HAYSTACK_1, UPSTREAM_2])
    assert [(r.source_id, r.trajectory is None) for r in records] == [
        (HAYSTACK_1, True),
        (UPSTREAM_1, False),
        (UPSTREAM_2, True),
    ]
    assert [r.picked.raw_session_sha256 for r in records if r.picked is not None] == [
        HAY_RUN_1,
        RUN_1,
        RUN_2,
    ]
    assert {request.split(":")[0] for request in asked(counts)} == {RUN_1}
    assert report.picks == PicksReport(
        trajectories=PickTally(picks=1, lines=1, problems=0),
        haystack=PickTally(picks=2, lines=2, problems=0),
        caps=ONE_AND_TWO,
        sessions_only=False,
        redone=0,
        unread=None,
    )


def test_a_rerun_resumes_past_the_trajectory_and_haystack_lines_there_and_makes_no_call(
    tmp_path: Path,
) -> None:
    """A rerun over the same records file counts every pick done, the haystack lines by their hash as the trajectory lines are, selects nothing, calls no worker and leaves the file as it was."""

    out = tmp_path / "records.jsonl"
    first = picks_options(tmp_path, out, caps=ONE_AND_TWO)
    draft(first)
    written = out.read_text(encoding="utf-8")

    again = draft(replace(first, scripts=FORBIDDEN_SCRIPTS, workers=2))

    assert (again.sessions, again.done, again.selected, again.kept) == (3, 3, [], [])
    assert (out.read_text(encoding="utf-8"), again.measured.models) == (written, {})
    assert again.picks == PicksReport(
        trajectories=PickTally(picks=1, lines=1, problems=0),
        haystack=PickTally(picks=2, lines=2, problems=0),
        caps=ONE_AND_TWO,
        sessions_only=False,
        redone=0,
        unread=None,
    )


def test_a_rerun_under_another_license_text_refuses_the_records_file_by_the_picks_setting(
    tmp_path: Path,
) -> None:
    """The license text is on every line, so a rerun handing another one is a run under other settings: refused by the report beside the file, the picks setting named, before any call."""

    out = tmp_path / "records.jsonl"
    first = picks_options(tmp_path, out)
    draft(first)
    other = tmp_path / "OTHER.md"
    other.write_text("Another license text.\n", encoding="utf-8")
    picks = replace(first.picks, license=GivenFile(str(other), Resolved(other)))

    with pytest.raises(
        ValueError,
        match=r"the report beside records.jsonl says the records were drafted under other settings, picks: another setting is a new --out",
    ):
        draft(replace(first, picks=picks, scripts=FORBIDDEN_SCRIPTS))


def test_a_dry_run_says_the_plan_and_the_estimate_and_calls_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run reads the three files and the tree, says the plan and the estimate with every posting worker a stand-in that would fail on its first request, and writes neither the records nor the report."""

    out = tmp_path / "records.jsonl"

    report = plan(picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS))

    err = capsys.readouterr().err
    assert (out.exists(), report_path(out).exists()) == (False, False)
    assert picked_lines(err) == [PLAN_LINE.rstrip("\n")]
    assert "estimate: 2 session(s)," in err
    assert report.picks == PicksReport(
        trajectories=PickTally(picks=2, lines=0, problems=0),
        haystack=PickTally(picks=2, lines=0, problems=0),
        caps=ShortlistCaps(trajectories=500, haystack=200),
        sessions_only=False,
        redone=0,
        unread=None,
    )
    assert report.settings.dry_run is True


def test_a_plan_over_max_calls_is_refused_before_any_call_with_the_two_figures(
    tmp_path: Path,
) -> None:
    """An estimate would pass --max-calls ends the run before the report is written and before any worker starts, the estimate's calls and the cap on the one line; a dry run says the same as a line and goes on."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS, max_calls=1)

    with pytest.raises(
        ValueError, match=r"^the plan's \d+ calls exceed --max-calls 1$"
    ) as refused:
        draft(given)

    assert (out.exists(), report_path(out).exists()) == (False, False)
    calls = int(str(refused.value).split()[2])
    assert calls > 1


def test_a_dry_run_over_max_calls_says_so_and_exits_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run over the cap is the operator's look at the figures: it says the calls and the cap and that a run would refuse, and returns its report."""

    out = tmp_path / "records.jsonl"

    report = plan(picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS, max_calls=1))

    err = capsys.readouterr().err
    assert report.settings.max_calls == 1
    assert any(
        line.startswith("plan: ")
        and line.endswith(" calls exceed --max-calls 1, which a run refuses")
        for line in err.splitlines()
    )


def test_a_dropped_pick_is_a_mismatch_the_end_refuses_with_the_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A trajectory pick dropped as too thin, here under more queries than any round can fill, is neither a line nor a recorded problem.

    After the report is written the end says the kind's figures on one line and refuses, exit by
    the command's ValueError route.
    """

    out = tmp_path / "records.jsonl"
    thin = picks_options(tmp_path, out, caps=ONE_AND_TWO, queries=50)

    with pytest.raises(
        ValueError, match=r"^the lines and the problems do not add up to the picks$"
    ):
        draft(thin)

    err = capsys.readouterr().err
    assert (
        "picks: trajectories: 0 line(s) and 0 problem(s) are not the 1 pick(s)" in err
    )
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert [dropped.source_id for dropped in dropped_of(out)] == [UPSTREAM_1]
    assert beside.stacked == [HAYSTACK_1, UPSTREAM_2]


def test_a_limited_run_says_the_count_line_and_refuses_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under --limit a run is not asked for every pick, so the end says the figures and holds nothing against them: the pilot's run over a few picks exits whole."""

    out = tmp_path / "records.jsonl"

    report = draft(picks_options(tmp_path, out, limit=1))

    assert (report.kept, report.stacked) == ([], [HAYSTACK_1])
    assert (
        "picks: trajectories: 0 line(s), 0 problem(s), 2 pick(s), cap 500; "
        "haystack: 1 line(s), 0 problem(s), 2 pick(s), cap 200"
    ) in capsys.readouterr().err


def test_a_chat_sources_picks_pass_the_door_without_a_session_model(
    tmp_path: Path,
) -> None:
    """A chat run records no session model by contract, so the door's rule that a session names its model holds under the agentic setting alone: the pinned example chats' picks reach the census."""

    folder, source = surveyed(tmp_path, source="example-chats")
    out = tmp_path / "records.jsonl"

    report = plan(
        options(
            out,
            paths=(),
            picks=picks_input(tmp_path, folder, source),
            max_calls=MAX_CALLS,
            scripts=FORBIDDEN_SCRIPTS,
        )
    )

    assert (report.sessions, report.unfit) == (4, [])
    assert report.picks is not None
    assert (report.picks.trajectories, report.picks.haystack) == (
        PickTally(picks=3, lines=0, problems=0),
        PickTally(picks=1, lines=0, problems=0),
    )


@pytest.mark.parametrize(
    ("field", "stranger"),
    [("raw_session_sha256", "f" * 64), ("source_id", "run-0099")],
    ids=["run id", "source id"],
)
def test_a_pick_without_a_summary_line_refuses_the_shortlist_by_the_picks_place(
    field: str, stranger: str, tmp_path: Path
) -> None:
    """A pick names a run the summaries do not hold under its identity, by its run id or by its source id: the shortlist is refused whole by the pick's kind and position before any read of the tree.

    The summary line gives the run's facts the door holds a document to; the pick's own
    source id is part of the identity that finds that line.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS)
    shortlist = given.picks.folder.path / "shortlist.json"
    document = json.loads(shortlist.read_text(encoding="utf-8"))
    document["trajectory_candidates"]["picks"].append(
        {**document["trajectory_candidates"]["picks"][0], field: stranger}
    )
    shortlist.write_text(json.dumps(document), encoding="utf-8")

    spelt = re.escape(given.picks.folder.as_given("shortlist.json"))
    with pytest.raises(
        ValueError,
        match=rf"^{spelt}: trajectory pick 3 of 3: summaries.jsonl holds no run under its identity$",
    ):
        plan(given)


def test_a_malformed_survey_file_is_refused_by_its_name_the_place_and_the_kind(
    tmp_path: Path,
) -> None:
    """The three files are validated whole before any read of the tree: a summaries line outside its contract is refused by the file's name, the line and the first problem's place and kind, never its text."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS)
    summaries = given.picks.folder.path / "summaries.jsonl"
    lines = summaries.read_text(encoding="utf-8").splitlines()
    second = json.loads(lines[1])
    second["tokens"] = "planted-words"
    lines[1] = json.dumps(second)
    summaries.write_text("\n".join(lines) + "\n", encoding="utf-8")

    spelt = re.escape(given.picks.folder.as_given("summaries.jsonl"))
    with pytest.raises(ValueError, match=rf"^{spelt}: line 2: tokens: ") as refused:
        plan(given)

    assert "planted" not in str(refused.value)


def lengthened(records: Path) -> dict[str, str]:
    """The written records with each session's system prompt lengthened past the build's floor, rewritten in place, and the session id each record's messages hash to after it, by the run id the record was picked as.

    The example runs are 43 to 71 words as the survey wrote them, under MIN_SESSION_TOKENS, so
    the build would refuse them as written; the prompt moves the ids with the messages and
    touches no tag the survey derived from the two sides' turns.
    """

    by_run = {}
    lines = []
    for line in records.read_text(encoding="utf-8").splitlines():
        document = json.loads(line)
        messages = document["messages"]
        if messages[0]["role"] == "system":
            messages[0]["text"] = f"{messages[0]['text']}\n\n{PROMPT['text']}"
        else:
            messages.insert(0, PROMPT)
        record = BuildRecord.model_validate(document)
        by_run[document["picked"]["raw_session_sha256"]] = session_id_of(
            session_bytes(record.messages)
        )
        lines.append(json.dumps(document))
    records.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    return by_run


def test_the_round_trip_through_root_build_reads_the_records_and_derives_the_format_booleans(
    tmp_path: Path,
) -> None:
    """The written file goes through root build as a reader's records do: one row per session under the id of its messages, and the row's two format booleans as the survey's summaries tagged the same scrubbed turns.

    The system prompt of each record is lengthened past the build's floor first, which moves
    the ids and no tag.
    """

    out = tmp_path / "records.jsonl"
    draft(picks_options(tmp_path, out, caps=ONE_AND_TWO))
    padded = lengthened(out)
    (tmp_path / "data").mkdir()
    tier = tmp_path / "data" / "public"

    report = write(out, GivenFolder(Given(str(tier)), tier), REFERENCE)

    assert report.problems == []
    assert report.hashes == {
        SOURCE: {
            HAYSTACK_1: padded[HAY_RUN_1],
            UPSTREAM_1: padded[RUN_1],
            UPSTREAM_2: padded[RUN_2],
        }
    }
    rows = read_rows(tier / "sources" / SOURCE / SESSIONS_FILE, SESSIONS_TABLE)
    tagged = {
        row.session_sha256: (row.dictated_format, row.own_format_instruction)
        for row in rows
    }
    summaries = (SURVEY_DATA / SOURCE / "summaries.jsonl").read_text(encoding="utf-8")
    expected = {
        padded[row["raw_session_sha256"]]: (
            row["tags"]["dictated_format"],
            row["tags"]["own_format_instruction"],
        )
        for row in map(json.loads, summaries.splitlines())
        if row["raw_session_sha256"] in padded
    }
    assert tagged == expected
    assert (tier / "sources" / SOURCE / "LICENSE.md").read_text(
        encoding="utf-8"
    ) == LICENSE


def test_a_record_carrying_a_token_count_or_a_strange_key_is_refused() -> None:
    """The writer counts tokens itself under the tier facts' tokenizer, so a line carrying a count, or any key the contract does not name, is refused."""

    record = BuildRecord.model_validate_json(
        (LOGS.parent / "records.jsonl").read_text(encoding="utf-8").split("\n")[0]
    )
    document = record.model_dump()

    with pytest.raises(RefusalError) as refused:
        BuildRecord.model_validate({**document, "tokens": 12})
    assert refused.value.error.errors()[0]["loc"] == ("tokens",)
    assert str(refused.value).endswith(": Extra inputs are not permitted")


@pytest.mark.parametrize(
    ("name", "value"),
    [("max_calls", 0), ("picks", {"source": "example-leaderboard"})],
    ids=["a cap of zero", "picks without a revision or a license"],
)
def test_the_settings_refuse_what_the_parser_refuses_of_the_picks_flags(
    name: str, value: object
) -> None:
    """The settings hold the picks flags' rules as types, so a report edited by hand is refused the same way: a cap under one, a picks block short of a field."""

    fields = Settings.model_validate(
        json.loads(EXPECTED_REPORT)["settings"], context=READ_BACK
    ).model_dump()

    with pytest.raises(ValidationError, match=name):
        Settings.model_validate({**fields, name: value}, context=READ_BACK)


@pytest.mark.parametrize(
    ("flags", "fragment"),
    [
        (
            (
                "{logs}",
                "--picks",
                "{folder}",
                "--license",
                "{license}",
                "--max-calls",
                "9",
            ),
            "--picks takes no positional input",
        ),
        (tuple(LOGS_FLAGS), "an input is required: session logs, or --picks"),
        (
            ("--picks", "{folder}", "--max-calls", "9"),
            "--license is required under --picks",
        ),
        (
            ("--picks", "{folder}", "--license", "{license}"),
            "--max-calls is required under --picks",
        ),
        (("{logs}", *LOGS_FLAGS, "--license", "{license}"), "--license needs --picks"),
        (
            ("{logs}", *LOGS_FLAGS, "--hf-token-env", "EXAMPLE_API_KEY"),
            "--hf-token-env needs --picks",
        ),
        (("{logs}", "--max-calls", "0"), "--max-calls: "),
        (
            ("--picks", "{license}", "--license", "{license}", "--max-calls", "9"),
            "--picks: not a folder",
        ),
        (
            ("--picks", "{folder}", "--license", "{folder}", "--max-calls", "9"),
            "--license: not a file",
        ),
        (
            (
                "--picks",
                "{folder}",
                "--license",
                "{license}",
                "--max-calls",
                "9",
                "--hf-token-env",
                "UNSET_EXAMPLE_TOKEN",
            ),
            "--hf-token-env: UNSET_EXAMPLE_TOKEN is unset or empty",
        ),
    ],
    ids=[
        "picks beside a positional",
        "neither input",
        "picks without a license",
        "picks without a cap",
        "a license without picks",
        "a token variable without picks",
        "a cap of zero",
        "picks naming a file",
        "a license naming a folder",
        "a token variable that is unset",
    ],
)
def test_the_command_line_tells_the_two_inputs_apart_by_the_flag_and_refuses_the_mixed_forms(
    flags: tuple[str, ...],
    fragment: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The input kind is the flag, never a path's shape: a line mixing the two, naming neither, or naming the picks without the license, the cap or a readable file is a usage error naming the flag, exit 2, before any read."""

    folder = tmp_path / "survey"
    folder.mkdir()
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    values = {"logs": str(LOG_A), "folder": str(folder), "license": str(license_file)}
    filled = [flag.format(**values) for flag in flags]

    with pytest.raises(SystemExit) as refused:
        args = build_parser().parse_args(argv_of(tmp_path, *filled))
        args.run(args)

    assert refused.value.code == 2
    assert fragment in capsys.readouterr().err


def test_the_command_line_hands_the_picks_input_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flags reach the run as one picks input: the folder and the license as given beside their paths, the cache root, the token read from the named variable and never from the line, the registry, and the cap."""

    folder = tmp_path / "survey"
    folder.mkdir()
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("EXAMPLE_HUB_TOKEN", "example-hub-token")
    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED_REPORT)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    args = build_parser().parse_args(
        argv_of(
            tmp_path,
            "--picks",
            str(folder),
            "--license",
            str(license_file),
            "--max-calls",
            "250",
            "--cache",
            str(cache),
            "--hf-token-env",
            "EXAMPLE_HUB_TOKEN",
            "--dry-run",
        )
    )
    args.run(args)

    (given,) = taken
    assert given.paths == []
    assert given.max_calls == 250
    assert given.picks == PicksInput(
        folder=GivenFolder(Given(str(folder)), folder),
        license=GivenFile(str(license_file), Resolved(license_file)),
        cache=cache.resolve(),
        hub_token="example-hub-token",
        sources=SOURCES,
    )
    assert KEY_VARIABLE not in str(given.picks)


def test_no_line_or_written_file_carries_the_token_the_folder_or_a_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The leak class on every line: the token's value, the picks folder, the license file's path and the tree's path reach neither the whole of stderr, the adapter's own notices included, nor the records nor the report.

    A run id and a task key, figures, do.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out)
    picks = replace(given.picks, hub_token="planted-raw-token")

    draft(replace(given, picks=picks))

    written = out.read_text(encoding="utf-8")
    beside = report_path(out).read_text(encoding="utf-8")
    err = capsys.readouterr().err
    for text in (written, beside, err):
        assert "planted-raw-token" not in text
        assert str(tmp_path) not in text
        assert "LICENSE.md" not in text
    assert RUN_1 in written and TASK_HASHES[UPSTREAM_1] in written


@pytest.mark.parametrize(
    "side", ["groups", "rows"], ids=["while listing", "while making the rows iterator"]
)
def test_the_readers_notice_is_said_by_the_locations_place_never_by_its_path(
    side: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reader that says a notice on stderr naming its location, a stored path, while listing a location or while making a group's rows iterator: the door holds the notice and says it by place and count alone; neither its words nor the path reach a line.

    The rows iterator is made before any row is pulled, and was once made outside the hold, so
    an eager reader's notice reached stderr whole.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out)
    source = given.picks.sources[SOURCE]
    if side == "groups":
        reader = Reader(groups=noisy_groups, rows=source.reader.rows)
        said = re.escape(
            "picks: location 1 of 1: 1 notice line(s) of the adapter kept out of the log"
        )
    else:
        reader = Reader(groups=source.reader.groups, rows=noisy_rows)
        said = r"picks: location 1 of 1: row group \d+: 1 notice line\(s\) of the adapter kept out of the log"
    noisy = replace(given.picks, sources={SOURCE: replace(source, reader=reader)})

    report = draft(replace(given, picks=noisy))

    err = capsys.readouterr().err
    assert re.search(said, err)
    assert ("notice: reading" in err, "planted-path" in err) == (False, False)
    assert (report.kept, report.stacked) == (
        [UPSTREAM_1, UPSTREAM_2],
        [HAYSTACK_1, HAYSTACK_2],
    )


def test_a_row_under_another_picks_source_id_matches_no_pick(tmp_path: Path) -> None:
    """A candidate matches its own pick by its own source id, never another pick's by membership: the two haystack rows' source ids exchanged after the survey leave both picks changed since the survey, and no haystack line is written."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, caps=ONE_AND_TWO)
    swapped_ids(rows_path(given.picks.sources[SOURCE]), HAYSTACK_1, UPSTREAM_2)

    report = draft(given)

    assert (report.kept, report.stacked) == ([UPSTREAM_1], [])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="changed since the survey",
            raw_session_sha256=HAY_RUN_1,
            pick="haystack",
        ),
        RefusedSession(
            source_id=identified(UPSTREAM_2),
            reason="changed since the survey",
            raw_session_sha256=RUN_2,
            pick="haystack",
        ),
    ]
    assert report.picks is not None
    assert report.picks.haystack == PickTally(picks=2, lines=0, problems=2)


def test_the_cap_binds_at_call_time_and_the_run_stops_before_the_call_that_passes_it(
    tmp_path: Path,
) -> None:
    """A redraft round makes calls the estimate did not count: under a cap equal to the estimate the run stops by place before the call that would pass it, the calls made at most the cap, the report written as interrupted."""

    out = tmp_path / "records.jsonl"
    estimate = plan(picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS, queries=8))
    cap = sum(model.calls for model in estimate.estimate.models.values())
    given = picks_options(tmp_path / "run", out, queries=8, max_calls=cap)

    with pytest.raises(
        ValueError,
        match=r"^the next send would pass --max-calls \d+: \d+ sent, \d+ open, at session [0-9a-f]{64} in the \w+ stage$",
    ):
        draft(given)

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    made = sum(model.calls for model in beside.measured.models.values())
    assert beside.interrupted is True
    assert 0 < made <= cap


def test_a_rerun_after_a_written_picks_row_is_gone_settles_the_pick_by_its_line(
    tmp_path: Path,
) -> None:
    """A written line settles its pick: a trajectory row and a haystack row gone from the source after the first run are no problem of the rerun, which counts the lines against the picks and refuses nothing."""

    out = tmp_path / "records.jsonl"
    first = picks_options(tmp_path, out, caps=ONE_AND_TWO)
    draft(first)
    rows = rows_path(first.picks.sources[SOURCE])
    without_row(rows, UPSTREAM_1)
    without_row(rows, HAYSTACK_1)

    again = draft(replace(first, scripts=FORBIDDEN_SCRIPTS))

    assert again.unfit == []
    assert again.picks == PicksReport(
        trajectories=PickTally(picks=1, lines=1, problems=0),
        haystack=PickTally(picks=2, lines=2, problems=0),
        caps=ONE_AND_TWO,
        sessions_only=False,
        redone=0,
        unread=None,
    )


def test_a_picks_file_the_system_will_not_read_is_placed_by_the_folders_spelling(
    tmp_path: Path,
) -> None:
    """A read the system refuses names the file under the folder as the operator spelt it, with the errno's words, never the resolved path or the system's own message: here a symlink to itself, which the system refuses for root too."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS)
    folder = given.picks.folder
    summaries = folder.path / "summaries.jsonl"
    summaries.unlink()
    summaries.symlink_to("summaries.jsonl")

    with pytest.raises(OSError) as refused:
        plan(given)

    assert str(refused.value) == (
        f"{folder.as_given('summaries.jsonl')}: Too many levels of symbolic links"
    )


@pytest.mark.parametrize("flag", ["--picks", "--license"], ids=["picks", "license"])
def test_the_picks_and_license_flags_refuse_a_path_the_system_will_not_probe_by_the_flag(
    flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path the system will not probe is a usage error naming the flag and the errno's words, exit 2, never an uncaught error out of the parse: here a name longer than the system allows, which it refuses for root too."""

    parent = tmp_path / "closed"
    parent.mkdir()
    folder = tmp_path / "survey"
    folder.mkdir()
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    values = {"--picks": str(folder), "--license": str(license_file)}
    values[flag] = str(parent / ("x" * 300))

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            argv_of(
                tmp_path,
                "--picks",
                values["--picks"],
                "--license",
                values["--license"],
                "--max-calls",
                "9",
            )
        )

    assert refused.value.code == 2
    assert f"argument {flag}: File name too long" in capsys.readouterr().err


def test_the_log_format_is_not_required_under_picks_and_the_relay_patterns_are_refused_beside_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The picks door reads no session log, so --log-format is not required under --picks and the run carries no reading.

    --relay-patterns beside --picks is a mixed input, a usage error naming the flag; the logs
    input without --log-format is the parser's refusal naming both inputs, before any run.
    """

    folder = tmp_path / "survey"
    folder.mkdir()
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    patterns = tmp_path / "patterns.json"
    patterns.write_text("[]\n", encoding="utf-8")
    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED_REPORT)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    line = [
        "root",
        "draft",
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *PICKS_MODELS_ARGV,
    ]
    picks = ["--picks", str(folder), "--license", str(license_file), "--max-calls", "9"]

    args = build_parser().parse_args([*line, *picks, "--dry-run"])
    args.run(args)
    (given,) = taken
    assert given.reading is None

    with pytest.raises(SystemExit) as mixed:
        args = build_parser().parse_args(
            [*line, *picks, "--relay-patterns", str(patterns)]
        )
        args.run(args)
    assert mixed.value.code == 2
    assert "--relay-patterns needs session logs" in capsys.readouterr().err

    with pytest.raises(SystemExit) as unread:
        build_parser().parse_args([*line, str(LOGS)])
    assert unread.value.code == 2
    assert (
        "one of the arguments --log-format --picks --queues is required"
        in capsys.readouterr().err
    )


def test_a_retry_past_the_cap_is_refused_before_it_is_sent_and_no_paid_call_passes_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry is a paid send the estimate never counted: under a cap equal to the control's count, a scorer batch answered 429 once makes the run stop by the cap's own refusal before the send that would pass it, every send made at most the cap.

    The control without the retry makes exactly the cap's count and exits whole.
    """

    out = tmp_path / "control" / "records.jsonl"
    control = draft(picks_options(tmp_path / "control", out, caps=ONE_AND_TWO))
    cap = sum(model.calls for model in control.measured.models.values())
    assert cap == CONTROL_CALLS
    scripted(
        tmp_path,
        monkeypatch,
        {score_request(RUN_1, "scorer-a"): {"status": 429, "times": 1}},
    )
    out = tmp_path / "retried" / "records.jsonl"
    given = picks_options(tmp_path / "retried", out, caps=ONE_AND_TWO, max_calls=cap)

    with pytest.raises(ValueError, match=rf"would pass --max-calls {cap}: "):
        draft(given)

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    made = sum(model.calls for model in beside.measured.models.values())
    assert beside.interrupted is True
    assert 0 < made <= cap


def test_the_picks_files_are_named_by_the_folders_spelling_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The argument's own text is no leak: a folder typed as ./alias names its files as ./alias/<name>, the leading ./ kept as typed, never a normalized or resolved form."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS)
    folder = given.picks.folder.path
    monkeypatch.chdir(folder.parent)
    typed = f"./{folder.name}"
    picks = replace(
        given.picks,
        folder=GivenFolder(Given(typed), Path(typed)),
    )
    (folder / "shortlist.json").unlink()
    (folder / "shortlist.json").symlink_to("shortlist.json")

    with pytest.raises(OSError) as refused:
        plan(replace(given, picks=picks))

    assert (
        str(refused.value)
        == f"{typed}/shortlist.json: Too many levels of symbolic links"
    )


def traffic_of(counts: Path) -> tuple[int, int]:
    """The stand-ins' traffic under the counts folder: the requests received, each one worker line and so one call of the ledger's, and the records answered among them."""

    received = 0
    answered = 0
    for line in (counts / "traffic.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event"] == "received":
            received += 1
        else:
            answered += 1

    return received, answered


def measured_calls(out: Path) -> tuple[int, bool]:
    """The calls the report beside the records file measured, and whether the run was interrupted."""

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))

    return sum(
        model.calls for model in beside.measured.models.values()
    ), beside.interrupted


def test_a_second_session_in_flight_never_spends_a_sent_reservation_and_every_received_call_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sessions in flight under a cap equal to the estimate, every reply slow, so the redraft round's calls pass it: the cap's refusal drains the outstanding replies before the stage ends and refunds no reservation of a request already sent.

    So the workers received exactly the calls the report counts, and never more than the cap.
    """

    counts = scripted(tmp_path, monkeypatch, {})
    monkeypatch.setenv("STAND_IN_CANDIDATE_SUFFIX", "[delay 120]")
    out = tmp_path / "records.jsonl"
    shape: dict[str, object] = {
        "caps": ShortlistCaps(trajectories=2, haystack=1),
        "queries": 8,
        "workers": 2,
        "window": 4,
        "retry": replace(RETRY, retries=0),
    }
    estimate = plan(
        picks_options(tmp_path / "plan", out, scripts=FORBIDDEN_SCRIPTS, **shape)
    )
    cap = sum(model.calls for model in estimate.estimate.models.values())
    given = picks_options(tmp_path, out, max_calls=cap, **shape)

    with pytest.raises(ValueError, match=rf"would pass --max-calls {cap}: "):
        draft(given)

    received, answered = traffic_of(counts)
    made, interrupted = measured_calls(out)
    assert interrupted is True
    assert received == made <= cap
    assert answered == received - measured_lost(out)


# The first scorer's batch over the first kept query's facts, answered 429 once, then held when sent again, then answered.
HELD_FACTS_BATCH = {
    score_request(RUN_1, "scorer-a", query(RUN_1, "a", 1)): {
        "status": 429,
        "times": 1,
        "hold": 120,
    }
}


def test_a_held_request_at_the_caps_refusal_keeps_its_attempts_and_the_answers_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scorer's facts batch answered 429 and then held by the route when the cap is near: the refusal of its re-send ends the stage after the drain.

    The retry it carried and every answer behind it are in the report, so the report counts what
    the workers charged.
    """

    counts = scripted(tmp_path, monkeypatch, HELD_FACTS_BATCH)
    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, caps=ONE_AND_TWO, window=4, max_calls=CONTROL_CALLS
    )

    with pytest.raises(ValueError, match=rf"would pass --max-calls {CONTROL_CALLS}: "):
        draft(given)

    received, answered = traffic_of(counts)
    made, interrupted = measured_calls(out)
    assert interrupted is True
    assert made == received <= CONTROL_CALLS
    assert answered == received - measured_lost(out)

    (tmp_path / "control").mkdir()
    scripted(tmp_path / "control", monkeypatch, HELD_FACTS_BATCH)
    control = draft(
        picks_options(
            tmp_path / "control",
            tmp_path / "control" / "records.jsonl",
            caps=ONE_AND_TWO,
            window=4,
            max_calls=CONTROL_CALLS + 2,
        )
    )

    assert (
        sum(model.calls for model in control.measured.models.values())
        == CONTROL_CALLS + 2
    )
    assert control.kept == [UPSTREAM_1]


def test_the_retried_runs_answers_are_all_counted_at_a_wider_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The planted retry, a scorer's queries batch answered 429 once, under a cap equal to the control's count, four requests in flight: the refusal drains the replies outstanding beside the refused send.

    So the report counts every answered call, as many as the stand-ins charged and at most the cap.
    """

    counts = scripted(
        tmp_path,
        monkeypatch,
        {score_request(RUN_1, "scorer-a"): {"status": 429, "times": 1}},
    )
    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, caps=ONE_AND_TWO, window=4, max_calls=CONTROL_CALLS
    )

    with pytest.raises(ValueError, match=rf"would pass --max-calls {CONTROL_CALLS}: "):
        draft(given)

    received, answered = traffic_of(counts)
    made, interrupted = measured_calls(out)
    assert interrupted is True
    assert made == received <= CONTROL_CALLS
    assert answered == received - measured_lost(out)


def measured_lost(out: Path) -> int:
    """The calls the report beside the records file holds as lost, a record never read for them."""

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))

    return sum(model.lost or 0 for model in beside.measured.models.values())


def test_the_sources_hub_locations_are_read_at_the_funnels_commit_and_disk_files_as_given() -> (
    None
):
    """The survey may have run at an earlier pin than the registry's: every primary hub location is rewritten to the funnel's commit, a companion entry between them passes as declared, and files on disk are read as they are.

    Files on disk under a commit revision are refused, since no disk file has one. A companion entry's path is the companion repository's own and carries no hub prefix, so
    a door that read it as a file on disk refused the whole source under a commit.
    """

    companion = FileEntry(repository="companion", path="docs/README")
    hub = replace(
        ISSUES,
        entries=(
            FileEntry(path=f"{HUB_REPOSITORY}@{'a' * 40}/rows.parquet"),
            companion,
            FileEntry(path=f"{HUB_REPOSITORY}@{'a' * 40}/more.parquet"),
        ),
    )
    disk = replace(ISSUES, entries=(FileEntry(path="rows.parquet"),))
    commit = HubCommit(commit="b" * 40)

    at_commit = (
        FileEntry(path=f"{HUB_REPOSITORY}@{'b' * 40}/rows.parquet"),
        companion,
        FileEntry(path=f"{HUB_REPOSITORY}@{'b' * 40}/more.parquet"),
    )
    assert entries_at(hub, commit) == at_commit
    assert entries_at(disk, DiskFiles()) == (FileEntry(path="rows.parquet"),)
    with pytest.raises(
        ValueError,
        match=r"^funnel.json: revision: a commit, which the source's files on disk cannot be read at$",
    ):
        entries_at(disk, commit)

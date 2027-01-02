"""The drafting pipeline over a survey's picks, resumed: a pick that changed under its session is redone and matches a fresh draft, a pick that left the shortlist loses its line, and a refused promotion keeps the file.

A picked record outside its contract is said by kind and field, and a caps change redoes a flipped list. The
run itself is test_root_draft_picks_run.py's and the records file's write path
test_root_draft_picks_write.py's.
"""

import errno
import json
import traceback
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.contracts import place_among
from helpers.picks import (
    HAYSTACK_1,
    HAYSTACK_2,
    MAX_CALLS,
    ONE_AND_TWO,
    SOURCE,
    UPSTREAM_1,
    UPSTREAM_2,
    argv_of,
    picks_input,
    picks_options,
)
from helpers.root_draft import FORBIDDEN_SCRIPTS, options, records_of
from helpers.root_draft_picks import (
    LEADERBOARD,
    SHARED_SESSION_MODELS,
    leaderboard_rows,
    surveyed_shared_session,
)
from helpers.survey import PINNED, issue_row

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import BuildRecord, Picked
from thirdviewbench.contracts.survey.hub import DiskFiles
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.input import PicksInput
from thirdviewbench.data.build.draft.records import PicksReport, PickTally, Report
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.survey.rules.rules import key_of
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.testing import entry_of, options_of, rows_file, rows_of


@pytest.mark.parametrize("order", ["given", "swapped"], ids=["given", "swapped"])
def test_two_summaries_sharing_a_run_id_are_told_apart_by_the_whole_identity_in_either_order(
    order: str, tmp_path: Path
) -> None:
    """Two rows of one content under two task keys and two models share a run id: the shortlist picks one by its task key and model, and the written line carries that row's source id and model, in either order of the rows, never the other row's."""

    rows = leaderboard_rows(SHARED_SESSION_MODELS)
    if order == "swapped":
        rows = [rows[1], rows[0], *rows[2:]]
    options_survey = options_of(PINNED, LEADERBOARD, tmp_path)
    entries = (entry_of(str(rows_file(PINNED, LEADERBOARD, tmp_path, rows))),)
    options_survey = replace(
        options_survey,
        source=replace(options_survey.source, entries=entries),
        shortlist=ShortlistCaps(trajectories=1, haystack=0),
    )
    survey(options_survey)
    shortlist = json.loads((options_survey.out / "shortlist.json").read_text())
    (pick,) = shortlist["trajectory_candidates"]["picks"]
    summaries = [
        json.loads(line)
        for line in (options_survey.out / "summaries.jsonl").read_text().splitlines()
    ]
    (chosen,) = [
        row
        for row in summaries
        if row["raw_session_sha256"] == pick["raw_session_sha256"]
        and row["task_sha256"] == pick["task_sha256"]
    ]
    other = [
        row
        for row in summaries
        if row["raw_session_sha256"] == pick["raw_session_sha256"] and row is not chosen
    ]
    assert pick["task_sha256"] == key_of("example-org__alpha-1")
    assert len(other) == 1 and other[0]["session_model"] != chosen["session_model"]
    picks = replace(
        picks_input(tmp_path, options_survey.out, options_survey.source),
        sources={LEADERBOARD: options_survey.source},
    )
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(), picks=picks, max_calls=MAX_CALLS))

    (record,) = records_of(out)
    assert (record.source_id, record.session_model) == (
        chosen["source_id"],
        chosen["session_model"],
    )
    assert (
        record.picked is not None and record.picked.task_sha256 == pick["task_sha256"]
    )
    assert report.unfit == []


# One component of a pick's identity changed alone in the shared-session rows' first row, by the column the adapter reads it from, with the provenance field that changes.
# The final message's length changes the session's bytes and so the run id; the renamed model keeps its family's token, so the tier table ranks it as before.
COMPONENT_CHANGES: dict[str, tuple[dict[str, object], str]] = {
    "model": ({"canonical_model": "example-model-a-v2"}, "session_model"),
    "repository": ({"repo": "example-org/gamma"}, "repo_sha256"),
    "task key": ({"instance_id": "example-org__alpha-9"}, "task_sha256"),
    "source id": ({"trajectory_id": "run-0009"}, "source_id"),
    "the session's bytes": ({"words": 13}, "raw_session_sha256"),
}


def shared_rows(
    change: dict[str, object] | None = None, without_first: bool = False
) -> list[dict[str, object]]:
    """The shared-session rows: as they are, without the first, or with the first changed by `change`, a column replaced or its final message `words` long."""

    rows = leaderboard_rows(SHARED_SESSION_MODELS)
    if without_first:
        return rows[1:]
    if change is None:
        return rows

    first = dict(rows[0])
    if "words" in change:
        case = SHARED_SESSION_MODELS[0]
        first = issue_row(
            rows_of(PINNED, LEADERBOARD)[1],
            int(str(change["words"])),
            trajectory_id=first["trajectory_id"],
            instance_id=first["instance_id"],
            repo=case["repo"],
            canonical_model=case["canonical_model"],
        )
    else:
        first.update(change)

    return [first, *rows[1:]]


def test_a_resume_redoes_a_pick_that_changed_under_its_session_and_matches_a_fresh_draft(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A written line settles a pick only when it is the same pick: the shared-session rows surveyed again under the opposite precedence pick the other model's row of the same content, and a resume over the first run's file redoes the pick.

    The resume drops the first line, drafts the new pick, and writes what a fresh draft of the
    new pick writes.

    The report counts the dropped line as redone and stderr says the count, never a model's name;
    the resend is a send, so the measured cost is not empty.
    """

    by_a = surveyed_shared_session(
        tmp_path, "a-first", shared_rows(), "example-model-a"
    )
    by_b = surveyed_shared_session(
        tmp_path, "b-first", shared_rows(), "example-model-b"
    )
    out = tmp_path / "records.jsonl"
    fresh = tmp_path / "fresh.jsonl"
    first = draft(options(out, paths=(), picks=by_a, max_calls=MAX_CALLS))
    (was,) = records_of(out)
    capsys.readouterr()

    again = draft(options(out, paths=(), picks=by_b, max_calls=MAX_CALLS))
    draft(options(fresh, paths=(), picks=by_b, max_calls=MAX_CALLS))

    (now,) = records_of(out)
    err = capsys.readouterr().err
    assert (was.session_model, now.session_model) == (
        "example-model-a",
        "example-model-b",
    )
    assert was.picked is not None and now.picked is not None
    assert was.picked.task_sha256 != now.picked.task_sha256
    assert records_of(out) == records_of(fresh)
    assert (first.picks is not None and first.picks.redone, again.picks) == (
        0,
        PicksReport(
            trajectories=PickTally(picks=1, lines=1, problems=0),
            haystack=PickTally(picks=0, lines=0, problems=0),
            caps=ShortlistCaps(trajectories=1, haystack=0),
            sessions_only=False,
            redone=1,
            unread=None,
        ),
    )
    assert again.measured.models != {}
    assert "picks: 1 line(s) of no current pick, dropped" in err
    assert "example-model" not in err


def resumed_over(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    before: PicksInput,
    after: PicksInput,
) -> tuple[BuildRecord, Report, list[BuildRecord], list[BuildRecord], str]:
    """The first survey's pick drafted, then the records file resumed over the second survey's: the first line, the resume's report, the file after it, a fresh draft of the second survey's pick, and the resume's stderr."""

    out = tmp_path / "records.jsonl"
    fresh = tmp_path / "fresh.jsonl"
    draft(options(out, paths=(), picks=before, max_calls=MAX_CALLS))
    (was,) = records_of(out)
    capsys.readouterr()

    again = draft(options(out, paths=(), picks=after, max_calls=MAX_CALLS))
    err = capsys.readouterr().err
    draft(options(fresh, paths=(), picks=after, max_calls=MAX_CALLS))

    return was, again, records_of(out), records_of(fresh), err


@pytest.mark.parametrize(
    ("component", "field"),
    [(name, field) for name, (_, field) in COMPONENT_CHANGES.items()],
    ids=list(COMPONENT_CHANGES),
)
def test_a_pick_changed_in_one_component_alone_is_redone_on_resume_and_matches_a_fresh_draft(
    component: str,
    field: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each component of a pick's identity on its own: the shared-session rows surveyed again with the first row changed in one column alone, the resume drops the line of the pick as it was, drafts the pick as it is, and writes what a fresh draft writes.

    The two provenance records differ in that field and no other.
    """

    change, _ = COMPONENT_CHANGES[component]
    by_a = surveyed_shared_session(tmp_path, "before", shared_rows(), "example-model-a")
    by_b = surveyed_shared_session(
        tmp_path, "after", shared_rows(change), "example-model-a"
    )

    was, again, now, fresh, err = resumed_over(tmp_path, capsys, by_a, by_b)

    (record,) = now
    assert was.picked is not None and record.picked is not None
    before_fields = was.picked.model_dump()
    after_fields = record.picked.model_dump()
    assert {
        name for name in before_fields if before_fields[name] != after_fields[name]
    } == {field}
    assert now == fresh
    assert again.picks is not None and again.picks.redone == 1
    assert "picks: 1 line(s) of no current pick, dropped" in err


def test_a_pick_that_left_the_shortlist_has_its_line_dropped_and_its_replacement_drafted_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run id gone from the shortlist, its row gone from the source: the resume drops its line, drafts the run the shortlist picked in its place once, and the lines and the problems add up to the picks."""

    by_a = surveyed_shared_session(tmp_path, "before", shared_rows(), "example-model-a")
    by_b = surveyed_shared_session(
        tmp_path, "after", shared_rows(without_first=True), "example-model-a"
    )

    was, again, now, fresh, err = resumed_over(tmp_path, capsys, by_a, by_b)

    (record,) = now
    assert was.picked is not None and record.picked is not None
    assert was.picked.raw_session_sha256 != record.picked.raw_session_sha256
    assert now == fresh
    assert again.picks == PicksReport(
        trajectories=PickTally(picks=1, lines=1, problems=0),
        haystack=PickTally(picks=0, lines=0, problems=0),
        caps=ShortlistCaps(trajectories=1, haystack=0),
        sessions_only=False,
        redone=1,
        unread=None,
    )
    assert "picks: 1 line(s) of no current pick, dropped" in err


def test_a_refused_estimate_after_the_picks_changed_leaves_the_file_and_its_report_as_they_were(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is rewritten until the estimate passes: a run over --max-calls 1 after the precedence switched is refused by the estimate, the records file and its report byte for byte as the first run left them and no drop said.

    A dry run says what it would drop and leaves both the same.
    """

    by_a = surveyed_shared_session(
        tmp_path, "a-first", shared_rows(), "example-model-a"
    )
    by_b = surveyed_shared_session(
        tmp_path, "b-first", shared_rows(), "example-model-b"
    )
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=by_a, max_calls=MAX_CALLS))
    before = (out.read_bytes(), report_path(out).read_bytes())
    capsys.readouterr()

    with pytest.raises(ValueError, match=r"max-calls"):
        draft(options(out, paths=(), picks=by_b, max_calls=1))
    refused = capsys.readouterr().err
    plan(options(out, paths=(), picks=by_b, max_calls=MAX_CALLS))
    planned = capsys.readouterr().err

    assert (out.read_bytes(), report_path(out).read_bytes()) == before
    assert "drop" not in refused
    assert "picks: 1 line(s) of no current pick, would drop" in planned
    assert not (out.parent / "records.jsonl.part").exists()


def test_a_picked_record_outside_its_contract_is_said_by_kind_field_and_failure_never_the_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A summary's source id holding a tab fails the summaries' contract at its line, the earliest boundary (it once passed on to the provenance record's): the command says the file under the flag's folder, the line, the field and the kind."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS)
    folder = given.picks.folder.path
    summaries = folder / "summaries.jsonl"
    rows = [
        json.loads(line) for line in summaries.read_text(encoding="utf-8").splitlines()
    ]
    for row in rows:
        if row["source_id"] == UPSTREAM_1:
            row["source_id"] = "example-probe-id\tgroup"
    summaries.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    monkeypatch.setitem(SOURCES, SOURCE, given.picks.sources[SOURCE])
    args = build_parser().parse_args(
        argv_of(
            tmp_path,
            "--picks",
            str(folder),
            "--license",
            str(given.picks.license.path),
            "--max-calls",
            "9",
            "--dry-run",
        )
    )

    with pytest.raises(SystemExit) as refused:
        args.run(args)

    err = capsys.readouterr().err
    assert str(refused.value) == (
        f"root draft: {folder / 'summaries.jsonl'}: line 2: source_id: string_pattern_mismatch"
    )
    assert ("example-probe-id" in str(refused.value), "example-probe-id" in err) == (
        False,
        False,
    )


def test_a_picked_record_refused_for_a_key_it_holds_says_the_key_by_position_never_by_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A provenance record refused for a key its contract forbids is said by the record's kind, the key's position among the document's keys and the kind's name: the key's text reaches no line, no stream and no traceback.

    What would drift silently: the in-memory renderer joined the report's location as it is,
    the key's text in it, and read a report a refusal restored past a worker boundary no longer
    carries.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, scripts=FORBIDDEN_SCRIPTS)
    folder = given.picks.folder.path
    planted = "EXAMPLE_PLANTED_KEY"
    document = {
        "source": "example-source",
        "raw_session_sha256": "a" * 64,
        "task_sha256": "589e4f5c232442f1" * 4,
        "repo_sha256": "c18f332e204503d8" * 4,
        "session_model": "example-model-a",
        "source_id": "example-upstream",
        "kind": "trajectory",
        "revision": DiskFiles().model_dump(),
    }

    def refusing(*_: object, **__: object) -> None:
        Picked.model_validate({**document, planted: "x"})

    monkeypatch.setitem(SOURCES, SOURCE, given.picks.sources[SOURCE])
    monkeypatch.setattr(draft_cli, "plan", refusing)
    args = build_parser().parse_args(
        argv_of(
            tmp_path,
            "--picks",
            str(folder),
            "--license",
            str(given.picks.license.path),
            "--max-calls",
            "9",
            "--dry-run",
        )
    )

    with pytest.raises(SystemExit) as refused:
        args.run(args)

    streams = capsys.readouterr()
    said = (
        streams.out + streams.err + "".join(traceback.format_exception(refused.value))
    )
    assert (
        str(refused.value)
        == f"root draft: Picked: {place_among(document, planted)}: extra_forbidden"
    )
    assert planted not in said


def test_a_caps_change_that_flips_a_picks_list_redoes_it_and_the_provenance_differs_in_the_kind_alone(
    tmp_path: Path,
) -> None:
    """The list a pick stands in is part of its identity: a run under one and two stacks the second trajectory pick as a haystack line, and a resume under the pinned caps drops that line, drafts the pick as a trajectory, and writes the other haystack pick.

    The two provenance records of the pick differ in the kind alone.
    """

    out = tmp_path / "records.jsonl"
    draft(picks_options(tmp_path / "a", out, caps=ONE_AND_TWO))
    (was,) = [r for r in records_of(out) if r.source_id == UPSTREAM_2]

    again = draft(picks_options(tmp_path / "b", out))

    (now,) = [r for r in records_of(out) if r.source_id == UPSTREAM_2]
    assert was.picked is not None and now.picked is not None
    before_fields, after_fields = was.picked.model_dump(), now.picked.model_dump()
    assert {
        name for name in before_fields if before_fields[name] != after_fields[name]
    } == {"kind"}
    assert (was.trajectory is None, now.trajectory is None) == (True, False)
    assert again.picks == PicksReport(
        trajectories=PickTally(picks=2, lines=2, problems=0),
        haystack=PickTally(picks=2, lines=2, problems=0),
        caps=ShortlistCaps(trajectories=500, haystack=200),
        sessions_only=False,
        redone=1,
        unread=None,
    )
    assert sorted(r.source_id for r in records_of(out)) == sorted(
        [HAYSTACK_1, UPSTREAM_1, HAYSTACK_2, UPSTREAM_2]
    )


def test_a_promotion_the_system_refuses_keeps_the_file_and_the_report_still_counts_the_calls_paid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the system refuses the part file's move into place, at the first session's end, the records file stays as it was, the part is removed, and the report records the calls paid up to then as interrupted, the refusal exiting by place and kind.

    The first session to end here is a stacked pick, written with no call, so the calls paid
    before the refusal are none and the report says so; the sends a drafted session paid before
    its own end are the ledger's the same way.
    """

    out = tmp_path / "records.jsonl"
    draft(picks_options(tmp_path / "a", out, caps=ONE_AND_TWO))
    before = out.read_bytes()
    original = Path.replace

    def refusing(self: Path, target: Path) -> Path:
        if self.name.endswith(".part"):
            raise PermissionError(errno.EACCES, "planted")

        return original(self, target)

    monkeypatch.setattr(Path, "replace", refusing)

    with pytest.raises(OSError, match=r"^records.jsonl: Permission denied$"):
        draft(picks_options(tmp_path / "b", out))

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert out.read_bytes() == before
    assert not (tmp_path / "records.jsonl.part").exists()
    assert sum(model.calls for model in beside.measured.models.values()) == 0
    assert (beside.interrupted, beside.kept, beside.stacked) == (True, [], [])

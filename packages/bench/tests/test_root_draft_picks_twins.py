"""Root draft over a run the shortlist places in both lists: counted on each side, as a line or a named problem, so the count line adds up and the run ends whole."""

from pathlib import Path

import pytest
from helpers.picks import (
    HAYSTACK_1,
    HAYSTACK_2,
    RUN_1,
    SOURCE,
    UPSTREAM_1,
    UPSTREAM_2,
    document_of,
    picked_lines,
    picks_options,
    rows_path,
    twinned,
    unreadable_row,
)
from helpers.root_draft import identified

from thirdviewbench.contracts.build import NamedAgenticSource, Picked
from thirdviewbench.contracts.survey.hub import DiskFiles
from thirdviewbench.contracts.survey.shortlist import PickKind
from thirdviewbench.data.build.draft.census import Census
from thirdviewbench.data.build.draft.input import Session
from thirdviewbench.data.build.draft.records import PickTally, RefusedSession
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import Done
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.survey.outputs.atif_store import FOLDER
from thirdviewbench.data.survey.sources.records import run_named

TWIN = "the same run stands in the other list"


@pytest.mark.parametrize("door", ["scan", "store"])
def test_a_run_in_both_lists_is_written_once_and_the_other_list_counts_it_as_a_named_problem(
    door: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first trajectory pick listed among the haystack picks too: its row is read once and written under its trajectory pick, the haystack pick is a problem naming the other list, and each list adds up, so the end refuses nothing; through either door.

    Before, the census kept one refusal per source id and dropped one beside a standing copy,
    so the second list came up short and the run exited on the count line; the store door
    handed the twin on a second time, which the census dropped the same way.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, store=door == "store")
    twinned(given.picks.folder.path)

    report = draft(given)

    err = capsys.readouterr().err
    assert (report.kept, report.stacked) == (
        [UPSTREAM_1, UPSTREAM_2],
        [HAYSTACK_1, HAYSTACK_2],
    )
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_1),
            reason=TWIN,
            raw_session_sha256=RUN_1,
            pick="haystack",
        )
    ]
    assert report.picks is not None
    assert (report.picks.trajectories, report.picks.haystack) == (
        PickTally(picks=2, lines=2, problems=0),
        PickTally(picks=3, lines=2, problems=1),
    )
    assert picked_lines(err) == [
        (
            "plan: source an unregistered source, revision files on disk, 2 trajectory pick(s) "
            "to draft, 3 haystack pick(s) to write, 1 pick(s) refused at the door"
        ),
        (
            "picks: trajectories: 2 line(s), 0 problem(s), 2 pick(s), cap 500; "
            "haystack: 2 line(s), 1 problem(s), 3 pick(s), cap 200"
        ),
    ]
    assert f"session refused, 1 of 1: {TWIN}" in err


def test_a_run_in_both_lists_whose_document_is_gone_from_the_store_is_a_problem_on_each_side(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The twin's document gone from the store: the pick is changed since the survey on each side, one problem per list under the one run id, and each list adds up under --sessions-only, the lines in the picks' order."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, sessions_only=True, store=True)
    twinned(given.picks.folder.path)
    document_of(given.picks.folder.path / FOLDER, UPSTREAM_1).unlink()

    report = draft(given)

    err = capsys.readouterr().err
    assert (report.kept, report.stacked) == ([], [UPSTREAM_2, HAYSTACK_1, HAYSTACK_2])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_1),
            reason="changed since the survey",
            raw_session_sha256=RUN_1,
            pick="trajectory",
        ),
        RefusedSession(
            source_id=identified(UPSTREAM_1),
            reason="changed since the survey",
            raw_session_sha256=RUN_1,
            pick="haystack",
        ),
    ]
    assert report.picks is not None
    assert (report.picks.trajectories, report.picks.haystack) == (
        PickTally(picks=2, lines=1, problems=1),
        PickTally(picks=3, lines=2, problems=1),
    )
    assert picked_lines(err)[-1] == (
        "picks: trajectories: 1 line(s), 1 problem(s), 2 pick(s), cap 500; "
        "haystack: 2 line(s), 1 problem(s), 3 pick(s), cap 200"
    )
    assert "2 pick(s) refused at the door" in err


def test_a_run_in_both_lists_refused_at_the_door_is_a_problem_on_each_side(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The twin's row refused by the adapter: the pick is refused once at the door and counted twice, one problem per list under the one run id and reason, and each list adds up under --sessions-only too."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, sessions_only=True)
    twinned(given.picks.folder.path)
    unreadable_row(rows_path(given.picks.sources[SOURCE]), UPSTREAM_1)

    report = draft(given)

    err = capsys.readouterr().err
    # One worker under --sessions-only writes in the walk's order, the rows' own.
    assert (report.kept, report.stacked) == ([], [HAYSTACK_1, HAYSTACK_2, UPSTREAM_2])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_1),
            reason="not found at the revision",
            raw_session_sha256=RUN_1,
            pick="trajectory",
        ),
        RefusedSession(
            source_id=identified(UPSTREAM_1),
            reason="not found at the revision",
            raw_session_sha256=RUN_1,
            pick="haystack",
        ),
    ]
    assert report.picks is not None
    assert (report.picks.trajectories, report.picks.haystack) == (
        PickTally(picks=2, lines=1, problems=1),
        PickTally(picks=3, lines=2, problems=1),
    )
    assert picked_lines(err)[-1] == (
        "picks: trajectories: 1 line(s), 1 problem(s), 2 pick(s), cap 500; "
        "haystack: 2 line(s), 1 problem(s), 3 pick(s), cap 200"
    )
    assert "2 pick(s) refused at the door" in err


def picked_session(raw_session_sha256: str, kind: PickKind, text: str) -> Session:
    """A session picked under UPSTREAM_1 as the picks door hands one to the census: two runs under one source id differ in their text and their run id."""

    message = {"role": "user", "text": text, "kind": "human", "provenance": "recorded"}
    run = run_named(
        SOURCE,
        None,
        source=SOURCE,
        source_id=UPSTREAM_1,
        pillar="coding",
        domain=None,
        session_model="example-model",
        repository=None,
        task=text,
        task_kind="session",
        language="en",
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[message],
    )
    picked = Picked(
        source=SOURCE,
        raw_session_sha256=raw_session_sha256,
        task_sha256="0" * 64,
        repo_sha256=None,
        session_model="example-model",
        source_id=UPSTREAM_1,
        kind=kind,
        revision=DiskFiles(),
    )
    named = NamedAgenticSource(
        pillar="coding",
        family="swe",
        source_url="https://example.com/issues",
        license="CC-BY-4.0",
        tier="public",
        name=SOURCE,
        license_text="An example license text for the test source.",
    )

    return Session(
        id=raw_session_sha256,
        source=named,
        run=run,
        tokens=1,
        seen=stripped_messages(run.messages),
        drafted=True,
        picked=picked,
    )


def test_the_census_keeps_a_retained_lines_key_for_its_pick_and_counts_a_competing_run_as_a_problem_whatever_the_order() -> (
    None
):
    """Two distinct picked runs under one (source, source id) are one line and one problem, as root build keys a session.

    On a fresh census the first met stands; on a resume whose records file retains one pick's
    line, that pick keeps its key when the other is met first, so the competitor is never
    written beside the retained line and root build never meets the pair.
    """

    first = picked_session("a" * 64, "trajectory", "the first run")
    second = picked_session("b" * 64, "trajectory", "the second run")
    picked = first.picked
    assert picked is not None
    key = (SOURCE, UPSTREAM_1)
    problem = "another pick stands under the same source id in its source"

    fresh = []
    for met in ((first, second), (second, first)):
        census = Census(SOURCE)
        for session in met:
            census.met(session)
        fresh.append(
            (
                census.versions[key].session,
                [r.raw_session_sha256 for r in census.unfit.values()],
            )
        )
    retained = Done(
        frozenset({first.id}), frozenset({key}), 1, 0, frozenset({picked.identity})
    )
    resumed = Census(SOURCE, retained)
    resumed.met(second)
    resumed.met(first)

    assert fresh == [(first.id, [second.id]), (second.id, [first.id])]
    assert resumed.versions[key].session == first.id
    assert [
        (r.source_id, r.raw_session_sha256, r.pick, r.reason)
        for r in resumed.unfit.values()
    ] == [(UPSTREAM_1, second.id, "trajectory", problem)]
    assert retained.holds(key, resumed.versions[key])

"""Root draft --picks reads its source once: the first pass keeps each standing session, and the writing pass takes them from the census in the walk's order, so no row group is read twice.

The logs door keeps none and reads the logs again for the writing pass, as before.
"""

import threading
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import RETRY
from helpers.picks import (
    HAYSTACK_1,
    HAYSTACK_2,
    SOURCE,
    UPSTREAM_1,
    UPSTREAM_2,
    picks_input,
    picks_options,
    regrouped,
    rows_path,
    surveyed,
)
from helpers.root_draft import options, records_of

from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.draft.census import (
    Census,
    Door,
    census_of,
    chosen,
)
from thirdviewbench.data.build.draft.input import Session, pick_sessions, read_picks
from thirdviewbench.data.build.draft.logs import set_logs
from thirdviewbench.data.build.draft.options import (
    SessionKey,
    key_of,
)
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import Done
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import parquet
from thirdviewbench.data.survey.sources.records import Reader, Row, RowGroup, Source

# The four picks' source ids in the rows' order, the walk's.
WALK_ORDER = [HAYSTACK_1, UPSTREAM_1, HAYSTACK_2, UPSTREAM_2]

# A records file with nothing in it yet, as the census reads one before the first run.
NOTHING_DONE = Done(frozenset(), frozenset(), 0, 0)


def counting(source: Source, counts: dict[int, int]) -> Source:
    """The source with its rows read through the parquet reader behind a count of the reads per row group index."""

    def rows(
        boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
    ) -> Iterator[Row]:
        counts[group.index] = counts.get(group.index, 0) + 1
        return parquet.READER.rows(boundary, group, columns, limit)

    return replace(source, reader=Reader(groups=parquet.READER.groups, rows=rows))


def picks_door(tmp_path: Path, counts: dict[int, int]) -> Door:
    """The picks door over the pinned survey staged under tmp_path, one row group per row, its reads counted."""

    folder, source = surveyed(tmp_path)
    assert regrouped(rows_path(source)) == 6

    return Door(
        read_picks(picks_input(tmp_path, folder, counting(source, counts))), frozenset()
    )


@pytest.mark.parametrize("sessions_only", [True, False])
def test_a_run_over_the_picks_reads_each_row_group_once_on_both_paths(
    tmp_path: Path, sessions_only: bool
) -> None:
    """A run reads every row group of the source once, the picks written as session lines alone and the picks drafted alike, and writes the four picks in the walk's order.

    Before, the plan's census read every group and the writing pass read them all again. The
    drafting path writes each record as its drafting ends, so its order is the walk's at one
    worker alone; the session lines keep the walk's order whatever the count.
    """

    out = tmp_path / "records.jsonl"
    workers = 1 if sessions_only is False else 2
    given = picks_options(tmp_path, out, sessions_only=sessions_only, workers=workers)
    source = given.picks.sources[SOURCE]
    assert regrouped(rows_path(source)) == 6
    counts: dict[int, int] = {}
    given = replace(
        given,
        picks=replace(given.picks, sources={SOURCE: counting(source, counts)}),
    )

    draft(given)

    assert counts == dict.fromkeys(range(6), 1)
    assert [r.source_id for r in records_of(out)] == WALK_ORDER


def test_the_census_holds_the_picks_standing_sessions_and_nothing_under_the_logs(
    tmp_path: Path,
) -> None:
    """Under the picks door the census keeps exactly one session per standing version, the pick's own, in the walk's order; under the logs door it keeps none: the memory the single read costs is the picks' sessions and nothing else."""

    counter = counter_of("words", 1)
    door = picks_door(tmp_path / "picks", {})
    picked = census_of(
        options(tmp_path / "picks.jsonl", paths=()), (), counter, door, NOTHING_DONE
    )

    assert picked.holding
    assert [key[1] for key in picked.kept] == WALK_ORDER
    assert all(
        picked.kept[key].id == version.session
        and picked.kept[key].run.source_id == key[1]
        for key, version in picked.versions.items()
    )

    given = options(tmp_path / "logs.jsonl")
    logs_input = given.logs()
    logs = census_of(
        given,
        (),
        counter,
        Door(None, frozenset(), logs=set_logs(logs_input.logs, logs_input.reading)),
        NOTHING_DONE,
    )

    assert not logs.holding
    assert logs.kept == {}
    assert logs.versions


def test_the_writing_pass_hands_the_kept_sessions_out_in_the_walks_order_without_a_read(
    tmp_path: Path,
) -> None:
    """The writing pass yields the selected sessions from the census in the walk's order whatever order the selection names them in, reads no row group, and notes no change."""

    counter = counter_of("words", 1)
    counts: dict[int, int] = {}
    door = picks_door(tmp_path, counts)
    given = options(tmp_path / "records.jsonl", paths=())
    census = census_of(given, (), counter, door, NOTHING_DONE)
    assert counts == dict.fromkeys(range(6), 1)
    changed: dict[SessionKey, str] = {}

    handed = list(
        chosen(
            given,
            census,
            list(reversed(list(census.versions))),
            changed,
            (),
            counter,
            threading.Event(),
            door,
        )
    )

    assert [h.run.source_id for h in handed if isinstance(h, Session)] == WALK_ORDER
    assert all(isinstance(h, Session) for h in handed)
    assert counts == dict.fromkeys(range(6), 1)
    assert changed == {}


def test_a_second_pick_under_a_standing_key_and_a_duplicate_leave_the_kept_as_they_leave_the_versions(
    tmp_path: Path,
) -> None:
    """A second run met under a key that stands is a problem, never a second kept session, and a session the census refuses as another's duplicate is kept no more: the kept sessions are the standing versions, exactly."""

    folder, source = surveyed(tmp_path)
    picks = read_picks(picks_input(tmp_path, folder, source))
    first, second, *_ = [
        h
        for h in pick_sessions(picks, RETRY, (), counter_of("words", 1), set())
        if isinstance(h, Session)
    ]
    longer = replace(
        first,
        id="a" * 64,
        run=first.run.model_copy(
            update={"messages": [*first.run.messages, *first.run.messages[-1:]]}
        ),
    )
    census = Census(holding=True)

    census.met(first)
    census.met(second)
    census.met(longer)

    assert [key[1] for key in census.kept] == [
        first.run.source_id,
        second.run.source_id,
    ]
    assert census.kept[key_of(first)] is first
    assert set(census.kept) == set(census.versions)

    twin = replace(second, run=second.run.model_copy(update={"source_id": "run-twin"}))
    census.met(twin)
    census.refuse_duplicates()

    assert "run-twin" not in {key[1] for key in census.kept}
    assert "run-twin" not in {key[1] for key in census.versions}
    assert set(census.kept) == set(census.versions)

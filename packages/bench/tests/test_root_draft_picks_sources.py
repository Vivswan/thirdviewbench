"""The picks door over two other pinned sources: a row re-read through the survey's own steps hashes to its summary's run id, so every pick is matched.

Dr. Tulu's rows name no model, so the registry's declared model is the summary's and the
session's; PostTrainBench's rows take their domain from the declaration and their opening turn
from the companion, so a re-read short of either is another session than the survey's.
"""

import json
from pathlib import Path

import pytest
from helpers.audit import RETRY
from helpers.picks import picks_input, surveyed
from helpers.survey import DATA as SURVEY_DATA

from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.draft.input import (
    RefusedSession,
    Session,
    pick_sessions,
    read_picks,
)


def summaries_of(source: str) -> dict[str, dict[str, object]]:
    """The pinned survey's summaries by source id."""

    lines = (SURVEY_DATA / source / "summaries.jsonl").read_text(encoding="utf-8")

    return {
        summary["source_id"]: summary for summary in map(json.loads, lines.splitlines())
    }


@pytest.mark.parametrize(
    ("source", "source_ids", "domain"),
    [
        ("dr-tulu", ["example-1", "example-2"], None),
        (
            "posttrainbench",
            [
                "example-job__example-task-1",
                "example-job__example-task-3",
                "example-job__example-task-4",
                "example-job__example-task-5",
            ],
            "ml",
        ),
    ],
    ids=["a declared model", "a declared domain and a companion turn"],
)
def test_every_pick_of_a_source_shaped_by_its_declaration_is_matched_as_the_survey_hashed_it(
    source: str, source_ids: list[str], domain: str | None, tmp_path: Path
) -> None:
    """Every trajectory pick of the pinned shortlist comes through the door as a session, none refused: its messages hash to the summary's run id, its session model is the summary's, the declared one included, and its domain the declaration's.

    Before, the door read a row through the adapter and the scrub alone: Dr. Tulu's picks were
    refused as naming no model, and PostTrainBench's were another session, their domain null and
    their opening turn missing.
    """

    folder, staged = surveyed(tmp_path, None, source)
    picks = read_picks(picks_input(tmp_path, folder, staged))
    summaries = summaries_of(source)

    handed = list(
        pick_sessions(picks, RETRY, (), counter_of("words", 1), settled=set())
    )

    assert [h for h in handed if isinstance(h, RefusedSession)] == []
    sessions = [h for h in handed if isinstance(h, Session)]
    assert [s.run.source_id for s in sessions] == source_ids
    assert [s.id for s in sessions] == [
        summaries[source_id]["raw_session_sha256"] for source_id in source_ids
    ]
    assert [s.run.session_model for s in sessions] == [
        summaries[source_id]["session_model"] for source_id in source_ids
    ]
    assert {s.run.domain for s in sessions} == {domain}
    assert all(s.drafted for s in sessions)

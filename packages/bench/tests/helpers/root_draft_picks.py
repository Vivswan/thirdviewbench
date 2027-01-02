"""What the picks run's three test modules share: the leaderboard-shaped example issues and their rows, the shared-session models and tier tables, the survey over them as a picks input, and the control's call count."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from helpers.picks import SOURCE, picks_input
from helpers.survey import PINNED, issue_row

from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.contracts.survey.tiers import FileTiers
from thirdviewbench.data.build.draft.input import PicksInput
from thirdviewbench.data.survey.rules.tiers import read_table
from thirdviewbench.data.survey.run import survey
from thirdviewbench.testing import entry_of, options_of, rows_file, rows_of

# The example issues, leaderboard-shaped rows, serve the shared-session cases: two rows of one content, so one run id, under two task keys, two repositories and two models.
LEADERBOARD = SOURCE


SHARED_SESSION_MODELS = [
    {"repo": "example-org/alpha", "words": 12, "canonical_model": "example-model-a"},
    {"repo": "example-org/beta", "words": 12, "canonical_model": "example-model-b"},
    {"repo": "example-org/alpha", "words": 10, "canonical_model": "example-model-a"},
]


def leaderboard_rows(cases: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """One issue run per case over the second hand-written row, run-0001 on, each on a task of its own, with the case's words and columns."""

    base = rows_of(PINNED, LEADERBOARD)[1]

    return [
        issue_row(
            base,
            trajectory_id=f"run-{index:04d}",
            instance_id=f"example-org__alpha-{index}",
            **case,
        )
        for index, case in enumerate(cases, 1)
    ]


# Two tier tables over the shared-session models, each putting one model's family first, so the shortlist's one trajectory pick is that model's row of the shared content.
TIERS_BY_FIRST = {
    "example-model-a": (
        "families:\n"
        "  - name: example-a\n    tier: 1\n    tokens: [model-a]\n"
        "  - name: example-b\n    tier: 2\n    tokens: [model-b]\n"
    ),
    "example-model-b": (
        "families:\n"
        "  - name: example-b\n    tier: 1\n    tokens: [model-b]\n"
        "  - name: example-a\n    tier: 2\n    tokens: [model-a]\n"
    ),
}


def surveyed_shared_session(
    tmp_path: Path,
    name: str,
    rows: list[dict[str, object]],
    first: str,
    caps: ShortlistCaps | None = None,
) -> PicksInput:
    """The leaderboard `rows` surveyed under `name` with the table that puts `first` first, under `caps`, one trajectory pick and no haystack unless given: the picks input over that survey.

    Every survey under tmp_path reads the one source at files on disk under the one license and
    caps, so a resume across two of them passes the settings guard.
    """

    folder = tmp_path / name
    (folder / "rows").mkdir(parents=True)
    entries = (entry_of(str(rows_file(PINNED, LEADERBOARD, folder / "rows", rows))),)
    table = folder / "tiers.yaml"
    table.write_text(TIERS_BY_FIRST[first], encoding="utf-8")
    options_survey = options_of(PINNED, LEADERBOARD, folder)
    options_survey = replace(
        options_survey,
        source=replace(options_survey.source, entries=entries),
        shortlist=caps or ShortlistCaps(trajectories=1, haystack=0),
        tiers=read_table(table, FileTiers),
    )
    survey(options_survey)

    return replace(
        picks_input(tmp_path, options_survey.out, options_survey.source),
        sources={LEADERBOARD: options_survey.source},
    )


# The calls a run over the one-and-two shortlist makes with nothing planted: the one drafted session's eighteen draft calls, twelve scorer batches and six embed requests.
CONTROL_CALLS = 36

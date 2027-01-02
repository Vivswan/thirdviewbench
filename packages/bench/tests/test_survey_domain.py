"""A research source's domain declaration read through the survey: a per-run table's refusals counted under one kind, the no-domain-field fact on every run of such a source, a refused row included, and a whole-source word on every run alike.

What would drift silently: the funnel's key fragmenting by row, or the empty run a refused row
stands as slipping past the source's declaration, so the facts under-count the runs.
"""

import json
from pathlib import Path

from helpers.code import CODE
from helpers.survey import JSONL_READER

from thirdviewbench.contracts.root import Domain
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import (
    DOMAIN_OUTSIDE_FIVE,
    NO_DOMAIN_FIELD,
    PER_RUN,
    DomainDeclaration,
    Message,
    Run,
)
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources.records import (
    DOMAIN_OUTSIDE_TABLE,
    Row,
    Source,
    agentic_source,
    domain_of,
    outside_the_five,
    required_text,
)

NAME = "example-research"

# The adapter's table: the set's own words on the left, the five on the right, None for a task outside them.
TABLE: dict[str, Domain | None] = {
    "quantum": "physics",
    "bio-lab": "biology",
    "hydrology": None,
}

# A path-shaped value a row holds where a domain word belongs: in no output below.
PLANTED = "/example/planted/unlisted-domain"

# Six rows, each a task of its own; the fourth's task is null, which the adapter refuses by the house helper's kind.
ROWS: list[Row] = [
    {"id": "run-1", "task": "T001", "domain": "quantum"},
    {"id": "run-2", "task": "T002", "domain": "bio-lab"},
    {"id": "run-3", "task": "T003", "domain": PLANTED},
    {"id": "run-4", "task": None, "domain": f"{PLANTED}-two"},
    {"id": "run-5", "task": "T005", "domain": "quantum"},
    {"id": "run-6", "task": "T006", "domain": "bio-lab"},
]

# The outputs a survey writes, read whole for the leak check.
OUTPUTS = (
    "summaries.jsonl",
    "lengths.json",
    "reach.json",
    "hand-check.jsonl",
    "shortlist.json",
    "funnel.json",
)


def messages_of() -> list[Message]:
    """A question and its final report, the same for every row."""

    return [
        Message(
            role="user",
            text="What is the answer?",
            tool_calls=[],
            kind="human",
            provenance="recorded",
        ),
        Message(
            role="assistant",
            text="Final report: the answer is one.",
            tool_calls=[],
            kind="assistant",
            provenance="recorded",
        ),
    ]


def run_fields(row: Row) -> dict[str, object]:
    """The fields every form's run_of shares: the task read by the house helper, which refuses a row without one by its kind."""

    return {
        "source": NAME,
        "source_id": required_text(row, "id", NAME),
        "pillar": "research",
        "session_model": "example/model-a",
        "repository": None,
        "task": required_text(row, "task", NAME),
        "task_kind": "question",
        "language": "unknown",
        "verifiable": False,
        "resolved": None,
        "ended": True,
        "end_kind": "final_report",
        "messages": messages_of(),
    }


def run_of_table(row: Row) -> Run:
    """The per-run form: the domain from the row's own field through the table, a row declaring the task outside the five counted as its fact."""

    domain = domain_of(TABLE, row.get("domain"), NAME)

    return Run(**run_fields(row), domain=domain, facts=outside_the_five(domain))


def run_of_plain(row: Row) -> Run:
    """The whole-source and no-field forms: the adapter writes no domain."""

    return Run(**run_fields(row))


def source_of(declaration: DomainDeclaration, rows: Path) -> Source:
    """The hand-written research source under the declaration, over the rows file."""

    return Source(
        name=NAME,
        record=agentic_source(
            "research", "research", "https://example.com/set", "Apache-2.0", "private"
        ),
        entries=(FileEntry(path=str(rows)),),
        columns=("id", "task", "domain"),
        reader=JSONL_READER,
        version="1",
        run_of=run_of_table if declaration == PER_RUN else run_of_plain,
        grading="none",
        domain=declaration,
    )


def surveyed(
    declaration: DomainDeclaration, rows: list[Row], folder: Path
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """The funnel and the summary lines of a survey over the rows under the declaration."""

    path = folder / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out = folder / "out"
    survey(
        Options(
            source=source_of(declaration, path),
            out=out,
            code=CODE,
            tokenizer="words",
            workers=2,
        )
    )
    funnel = json.loads((out / "funnel.json").read_text(encoding="utf-8"))
    lines = (out / "summaries.jsonl").read_text(encoding="utf-8").splitlines()

    return funnel, [json.loads(line) for line in lines]


def test_a_table_s_unlisted_values_count_under_one_kind_and_reach_no_output(
    tmp_path: Path,
) -> None:
    """Two rows whose words are outside the table are two refusals of one kind in the funnel, never one per row; their read siblings carry the table's words; a row whose word the table maps to None is a kept run with no domain and the fact counted.

    The planted values stand in the rows alone. The fourth row is given a task here, so both
    refusals are the table's: the third and the
    fourth row's words are outside it. The fifth row's word is a table row declaring the task
    outside the five: a kept run, no refusal.
    """

    rows = [
        *ROWS[:3],
        {"id": "run-4", "task": "T004", "domain": f"{PLANTED}-two"},
        {"id": "run-5", "task": "T005", "domain": "hydrology"},
    ]

    funnel, summaries = surveyed(PER_RUN, rows, tmp_path)

    assert funnel["problems"] == {DOMAIN_OUTSIDE_TABLE: 2}
    assert funnel["facts"] == {DOMAIN_OUTSIDE_FIVE: 1}
    assert [line.get("domain") for line in summaries] == [
        "physics",
        "biology",
        None,
        None,
        None,
    ]
    assert [line["problems"] for line in summaries[2:4]] == [
        [DOMAIN_OUTSIDE_TABLE],
        [DOMAIN_OUTSIDE_TABLE],
    ]
    assert (summaries[4]["problems"], summaries[4]["facts"]) == (
        [],
        {DOMAIN_OUTSIDE_FIVE: 1},
    )
    written = "".join(
        (tmp_path / "out" / name).read_text(encoding="utf-8") for name in OUTPUTS
    )
    assert PLANTED not in written
    assert PLANTED in (tmp_path / "rows.jsonl").read_text(encoding="utf-8")


def test_the_no_domain_field_fact_is_on_every_run_of_such_a_source_a_refused_row_included(
    tmp_path: Path,
) -> None:
    """Six rows under no domain field, one refused by the adapter for a missing task: six summaries, each without a domain and each carrying the fact, the funnel counting it six times beside the one refusal.

    The positive control: the six rows each with a task read as six runs, the fact counted six
    times and no problem.
    """

    (tmp_path / "one-refused").mkdir()
    (tmp_path / "all-read").mkdir()
    whole = [*ROWS[:3], {**ROWS[3], "task": "T004"}, *ROWS[4:]]

    funnel, summaries = surveyed(NO_DOMAIN_FIELD, ROWS, tmp_path / "one-refused")
    control, read = surveyed(NO_DOMAIN_FIELD, whole, tmp_path / "all-read")

    assert (funnel["runs_in"], funnel["facts"], funnel["problems"]) == (
        6,
        {NO_DOMAIN_FIELD: 6},
        {"a row has no task": 1},
    )
    assert len(summaries) == 6
    assert all("domain" not in line for line in summaries)
    assert [line["facts"] for line in summaries] == [{NO_DOMAIN_FIELD: 1}] * 6
    assert (control["runs_in"], control["facts"], control["problems"]) == (
        6,
        {NO_DOMAIN_FIELD: 6},
        {},
    )
    assert [line["facts"] for line in read] == [{NO_DOMAIN_FIELD: 1}] * 6


def test_a_whole_source_word_is_on_every_run_of_the_source_a_refused_row_included(
    tmp_path: Path,
) -> None:
    """Six rows under one word, one refused for a missing task: six summaries each carrying the word, the refused row's among them, since the declaration is known when the adapter refuses."""

    funnel, summaries = surveyed("chemistry", ROWS, tmp_path)

    assert (funnel["runs_in"], funnel["problems"]) == (6, {"a row has no task": 1})
    assert [line["domain"] for line in summaries] == ["chemistry"] * 6
    assert all(NO_DOMAIN_FIELD not in line.get("facts", {}) for line in summaries)

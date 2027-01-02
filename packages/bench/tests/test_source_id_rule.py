"""The source id's one rule across every record that persists one and every reader of an index: the dataset's own relative name, never a machine's path, refused by the field and the kind and never by the value, wherever the id is written or read.

The rule once covered the build contracts alone. The survey's run, its summary and hand check,
the sibling opener, the store's slot and index line and the tier's session row admitted an absolute
path. The survey could persist it in the summary, sampled hand check, document and index, and the
staging door could pass it to paid calls before the build refused it. Root check accepted two
rows under one source id in a source where the staging door and the writer refused the
repeat: the readers now share one check, IdentityLines in data/build/check/records.py.
"""

import json
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Annotated, get_args, get_origin

import pytest
from helpers.replay import INDEXED, run_tier
from helpers.replay import SESSIONS as RUN_SESSIONS
from helpers.root import (
    SESSIONS,
    SIMILAR,
    SUBAGENT,
    TASK,
    rewritten_row,
    scratch_tiers,
    with_sessions,
)
from helpers.root import run as root_check
from helpers.root_build import AGENT
from helpers.root_draft import FORBIDDEN_SCRIPTS, options
from helpers.store_tier import STAGING, staged
from helpers.survey import ISSUES, PINNED, issue_run
from pydantic import AfterValidator, BaseModel

from thirdviewbench.contracts.atif import NAMESPACE, IndexLine, TrajectorySlot
from thirdviewbench.contracts.build import BuildReport
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import SourceIdReason, relative_id
from thirdviewbench.contracts.store import SESSIONS_FILE, SessionRow
from thirdviewbench.contracts.survey.companion import SiblingOpener
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.contracts.survey.summary import HandCheckRun, RunSummary
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.survey.outputs.outputs import SUMMARIES
from thirdviewbench.data.survey.rules.rules import UNREAD_KIND
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.records import Row, RowShapeError, run_named
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.run.replay.tier import read_tier
from thirdviewbench.testing.namespaces import contracts_modules
from thirdviewbench.testing.runs import options_of, summaries_in
from thirdviewbench.workers import PACKAGE

# The pinned survey of the example chats: one hand-written document of each record kind.
SURVEY = PACKAGE / "tests" / "data" / "survey" / "example-chats"

# One id per reason the rule refuses, each a machine's path a dataset could spell, with a word no pinned record carries.
PATHS: dict[SourceIdReason, str] = {
    SourceIdReason.LEADING_BLANK: " planted/0001",
    SourceIdReason.ABSOLUTE: "/planted/0001",
    SourceIdReason.PARENT_STEP: "planted/../0001",
}

# A chat run of no turns, the fewest fields a Run takes.
RUN: dict[str, object] = {
    "source": "example-chats",
    "source_id": "chat-0001",
    "pillar": "chat",
    "session_model": None,
    "repository": None,
    "task": "a question",
    "task_kind": "chat",
    "language": "en",
    "verifiable": False,
    "resolved": None,
    "ended": True,
    "end_kind": "final_report",
    "messages": [],
}

# A build report of a run that wrote one session, the fewest fields the report takes.
REPORT: dict[str, object] = {
    "out_dir": "data/public",
    "sources": {},
    "hashes": {"example-source": {"run-0001": "a" * 64}},
    "problems": [],
    "tier_file": None,
    "wall_seconds": 0.0,
}

# The row of the example issues the survey's door meets a machine's path on.
PATHED_ROW = "run-0004"


def first_line(path: Path) -> dict[str, object]:
    """The first JSON line of a pinned file."""

    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def slot_of(index_line: dict[str, object]) -> dict[str, object]:
    """The bench's slot on the trajectory of the document the index line names."""

    document = SURVEY / "atif" / f"{index_line['hash']}.atif.jsonl"
    for line in document.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["type"] == "trajectory":
            return record["trajectory"]["extensions"][NAMESPACE]

    raise AssertionError("the pinned document holds no trajectory record")


def records() -> list[tuple[type[BaseModel], dict[str, object]]]:
    """Every record kind the rule was put on with a pinned document of it: the tier's session row, the survey's run, summary and hand check, the sibling opener, and the store's slot and index line."""

    index_line = first_line(SURVEY / "atif" / "index.jsonl")

    return [
        (SessionRow, TASK.model_dump()),
        (Run, RUN),
        (RunSummary, first_line(SURVEY / SUMMARIES)),
        (HandCheckRun, first_line(SURVEY / "hand-check.jsonl")),
        (
            SiblingOpener,
            {"kind": "sibling", "key_fields": ["task"], "source_id": "chat-0001"},
        ),
        (TrajectorySlot, slot_of(index_line)),
        (IndexLine, index_line),
    ]


RECORDS = records()


def carries_the_rule(annotation: object, metadata: list[object]) -> bool:
    """Whether a field's type is SourceId: the rule's own validator among the field's metadata, or among a union member's, so an optional id is read too."""

    if any(
        isinstance(item, AfterValidator) and item.func is relative_id
        for item in metadata
    ):
        return True

    return any(
        get_origin(member) is Annotated
        and carries_the_rule(member, list(member.__metadata__))
        for member in get_args(annotation)
    )


def fields_named_source_id() -> Iterator[tuple[str, type[BaseModel]]]:
    """Every model declared under the contracts package with a field named source_id, by its module and class: the package walked whole, so a record added tomorrow is read with no list to keep."""

    for module in contracts_modules():
        for value in vars(module).values():
            if not (isinstance(value, type) and issubclass(value, BaseModel)):
                continue

            if value.__module__ != module.__name__:
                continue

            if "source_id" in value.model_fields:
                yield module.__name__, value


def pathed_run_of(row: Row) -> Run:
    """The example issues' run for every row but one, whose source id reaches the survey's door as an absolute path: a module-level function, so a worker can unpickle it."""

    run = issue_run(row)
    if row["trajectory_id"] != PATHED_ROW:
        return run

    fields = {**run.model_dump(), "source_id": PATHS[SourceIdReason.ABSOLUTE]}

    return run_named(ISSUES.name, None, **fields)


def test_every_contract_field_named_source_id_is_typed_by_the_one_rule() -> None:
    """What would drift silently: a record field named source_id typed as non-empty text, as six were, admits a machine's path the build's record refuses, so the survey, the staging and the store carry the path until the build.

    The contracts are walked whole, the records the rule was put on are among what the walk
    finds (the positive control), and the check is seen red on a field of another type.
    """

    typed = {
        (module, cls.__name__): carries_the_rule(
            cls.model_fields["source_id"].annotation,
            cls.model_fields["source_id"].metadata,
        )
        for module, cls in fields_named_source_id()
    }

    assert {name for _, name in typed} >= {
        "SessionRow",
        "Run",
        "RunSummary",
        "HandCheckRun",
        "SiblingOpener",
        "TrajectorySlot",
        "IndexLine",
        "BuildRecord",
        "Picked",
        "Problem",
    }
    assert [key for key, holds in typed.items() if not holds] == []
    assert not carries_the_rule(
        RunSummary.model_fields["source"].annotation,
        RunSummary.model_fields["source"].metadata,
    )


@pytest.mark.parametrize("reason", list(SourceIdReason))
@pytest.mark.parametrize(
    ("model", "document"), RECORDS, ids=[model.__name__ for model, _ in RECORDS]
)
def test_a_record_s_source_id_that_is_a_machines_path_is_refused_by_the_field_and_the_kind(
    model: type[BaseModel], document: dict[str, object], reason: SourceIdReason
) -> None:
    """What would drift silently: each of these records admitted a machine's path as its source id where the build's record refused one.

    Each refuses it at construction by the field and the rule's sentence, the path in no
    problem, and the document as pinned still reads.
    """

    planted = PATHS[reason]

    with pytest.raises(RefusalError) as refused:
        validated({**document, "source_id": planted}, model)

    assert refused.value.problems() == [f"source_id: {reason}"]
    assert planted not in str(refused.value)
    assert validated(document, model).source_id == document["source_id"]


@pytest.mark.parametrize("reason", list(SourceIdReason))
def test_the_build_report_refuses_a_hashes_key_that_is_a_machines_path_by_its_place_and_the_kind(
    reason: SourceIdReason,
) -> None:
    """What would drift silently: the report's hashes map typed its inner key as text, so a report read back could carry a machine's path under a source where the writer puts validated ids.

    The key is refused by its place among the keys and the rule's sentence, never its text, and
    the report under a conforming key reads back as written.
    """

    planted = PATHS[reason]
    report = {**REPORT, "hashes": {"example-source": {planted: "a" * 64}}}

    with pytest.raises(RefusalError) as refused:
        validated(report, BuildReport)

    assert refused.value.problems() == [
        f"hashes key 1 of 1, key 1 of 1, [key]: {reason}"
    ]
    assert planted not in str(refused.value)
    assert validated(REPORT, BuildReport).hashes == REPORT["hashes"]


@pytest.mark.parametrize("reason", list(SourceIdReason))
def test_a_staged_row_whose_source_id_is_a_machines_path_is_refused_before_any_call(
    reason: SourceIdReason, tmp_path: Path
) -> None:
    """What would drift silently: a staged row carrying a machine's path passed the staging door and the census and was refused by the build's record after the paid calls.

    The door refuses the row at the column read, by its position in the file, the field and the
    rule's sentence, before any call, the path in no line, nothing written, and the stand-ins
    would fail the run on a first request.
    """

    root = staged(tmp_path)
    rewritten_row(
        Path("sources") / AGENT / SESSIONS_FILE,
        SessionRow,
        1,
        source_id=PATHS[reason],
    )(root)
    out = tmp_path / "records.jsonl"

    with pytest.raises(ValueError) as refused:
        draft(options(out, paths=(root,), reading=STAGING, scripts=FORBIDDEN_SCRIPTS))

    assert str(refused.value) == (
        f"path 1, source 1 of 2, {SESSIONS_FILE}: row group 0, offset 0: source_id: {reason}"
    )
    assert not out.exists()


def test_a_survey_run_whose_source_id_is_a_machines_path_is_refused_at_the_door_and_written_nowhere(
    tmp_path: Path,
) -> None:
    """What would drift silently: the survey's Run admitted a machine's path as its source id and stored it in the summary, the hand check, the document and the index before the pick refused it.

    The door refuses the run by the field and the rule's sentence, the row stands as an unread
    run named by its position, and the path is in no file the survey wrote, where the ids of
    the rows beside it are (the positive control).
    """

    planted = PATHS[SourceIdReason.ABSOLUTE]
    problem = f"source_id: {SourceIdReason.ABSOLUTE}"
    run_options = options_of(PINNED, ISSUES.name, tmp_path)
    run_options = replace(
        run_options, source=replace(run_options.source, run_of=pathed_run_of)
    )

    with pytest.raises(RowShapeError) as at_the_door:
        run_named(ISSUES.name, None, **{**RUN, "source_id": planted})
    funnel = survey(run_options)

    assert str(at_the_door.value) == f"{ISSUES.name}: {problem}"
    summaries = summaries_in(run_options.out / SUMMARIES)
    (unread,) = [summary for summary in summaries if summary.task_kind == UNREAD_KIND]
    assert unread.problems == (problem,)
    assert re.fullmatch(r"group \d+ row \d+", unread.source_id)
    assert funnel.problems[problem] == 1
    written = {
        path.relative_to(run_options.out).as_posix(): path.read_bytes()
        for path in run_options.out.rglob("*")
        if path.is_file()
    }
    assert [name for name, data in written.items() if planted.encode() in data] == []
    assert {name for name, data in written.items() if b"run-0001" in data} >= {
        SUMMARIES,
        "atif/index.jsonl",
    }


def test_root_check_names_two_session_rows_under_one_source_id_in_one_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: root check accepting two rows of one source under one source id, where the queues' reader and the staging door refuse the file.

    The check names the repeat by both rows in the shared sentence, the source id in no line.
    """

    root = scratch_tiers(tmp_path) / "public"
    repeated = SUBAGENT.model_copy(update={"source_id": TASK.source_id})
    with_sessions([TASK, repeated, SIMILAR])(root)

    code, _, err = root_check([str(root)], capsys)

    assert (code, err) == (
        1,
        [
            f"sessions: {SESSIONS}: row 2: names the source id of row 1",
            f"1 problem(s) under {root}",
        ],
    )
    assert TASK.source_id not in err[0]


def test_the_runner_refuses_a_tier_whose_source_indexes_one_source_id_twice(
    tmp_path: Path,
) -> None:
    """What would drift silently: the runner's tier reader keyed the index by session reference alone, so a tier with two rows under one source id in a source ran where root check names the repeat.

    The tier is refused by the source's position and both rows in the shared sentence, the id
    in no line, and the hand-written tier reads as before.
    """

    first, second, *rest = RUN_SESSIONS
    repeated = second.model_copy(update={"source_id": first.source_id})
    root = run_tier(tmp_path / "repeated", sessions=[first, repeated, *rest])

    with pytest.raises(ValueError) as refused:
        read_tier(root)

    assert str(refused.value) == "source 1 row 2: names the source id of row 1"
    assert first.source_id not in str(refused.value)
    assert len(read_tier(run_tier(tmp_path / "plain")).index) == len(INDEXED)

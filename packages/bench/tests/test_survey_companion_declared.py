"""The companion declared part over a hand-written source and companion folder: the opening human turn rebuilt by the declared rule from the run's own file, its two places, the opener places, the prep rule's steps, and the counted problems.

What would drift silently: a run whose source declares a companion would open without the user's turn, or
with one from the wrong file, and the survey would count it clean. The host stand-in is
test_survey_companion_host.py's and the dated table and template prep test_survey_companion_revisions.py's.
"""

import json
import re
from pathlib import Path

import pytest
from helpers.code import CODE
from helpers.contracts import place_among
from helpers.survey_companion import (
    COMMIT,
    NAME,
    PATH,
    PLANTED,
    PREP,
    READER,
    REBUILT,
    REVISIONS,
    RUNS,
    disk_declaration,
    example_run,
    opened_by,
    opener_over,
    repository_companion,
    run_of,
    source_over,
    written_folder,
)

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.companion import Companion
from thirdviewbench.contracts.survey.declared import Declared, FileEntry
from thirdviewbench.contracts.survey.run import Message, OpenerPlace, Run
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources.companion import CompanionError
from thirdviewbench.data.survey.sources.records import (
    Row,
    Source,
    agentic_source,
    session_bytes,
)
from thirdviewbench.readers.strict_yaml import validated

# The source declaring the record place: each row's own question is the opening human turn its adapter builds, the one place beside the companion's where a rebuilt human turn is admitted.
RECORD_NAME = "example-record"


RECORD_ROWS = (
    {"id": "run-one", "task": "one", "question": "Count the files."},
    {"id": "run-two", "task": "two", "question": "Name the files."},
)


def record_run_of(row: Row) -> Run:
    """A research run of the record source: the row's question as the rebuilt opening human turn, the adapter's own, before the three recorded turns the companion source's runs carry."""

    opening = Message(
        role="user",
        text=str(row["question"]),
        tool_calls=[],
        kind="human",
        provenance="rebuilt",
    )
    read = run_of({"id": row["id"], "task": row["task"], "kind": "DNA", "path": None})

    return read.model_copy(
        update={"source": RECORD_NAME, "messages": [opening, *read.messages]}
    )


def record_source_over(root: Path, place: OpenerPlace) -> Source:
    """The record source over its rows file written under the root, declaring the place given and no companion."""

    path = root / "records.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in RECORD_ROWS), encoding="utf-8"
    )

    return Source(
        name=RECORD_NAME,
        record=agentic_source(
            "research",
            "research",
            "https://example.com/record",
            "Apache-2.0",
            "private",
        ),
        entries=(FileEntry(path=str(path)),),
        columns=("id", "task", "question"),
        reader=READER,
        version="1",
        run_of=record_run_of,
        grading="pass_fail",
        opener_place=place,
        domain="ml",
    )


@pytest.mark.usefixtures("fresh_listings")
def test_a_survey_opens_each_listed_run_with_the_rebuilt_turn_and_counts_the_others(
    tmp_path: Path,
) -> None:
    """Two runs open with the human turn the rule rebuilds from their own files, the id by the file's position in the listing, and become complete; the three others keep their messages and each carries its one problem.

    The funnel pins both revisions and records the companion as declared, and a summary without
    a companion writes no companion key.
    """

    folder = written_folder(tmp_path)
    source = source_over(tmp_path, disk_declaration(folder))

    funnel = survey(
        Options(
            source=source,
            out=tmp_path / "out",
            code=CODE,
            tokenizer="words",
            workers=2,
        )
    )

    assert funnel.revision.kind == "files"
    assert funnel.declared == Declared(
        subsets=[],
        field_filters={},
        skip_files=[],
        model=None,
        companion=Companion(**disk_declaration(folder)),
    )
    assert funnel.declared.companion is not None
    assert funnel.declared.companion.opener.revisions[0].commit == COMMIT
    assert funnel.problems == {
        companions.UNLISTED: 1,
        companions.OUTSIDE_FORM: 1,
        companions.NO_PATH: 1,
    }
    lines = (
        (tmp_path / "out" / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    )
    summaries = {json.loads(line)["source_id"]: json.loads(line) for line in lines}
    assert {name: line.get("companion") for name, line in summaries.items()} == {
        "run-alpha": COMMIT,
        "run-beta": COMMIT,
        "run-gamma": None,
        "run-delta": None,
        "run-epsilon": None,
    }
    assert "companion" not in summaries["run-gamma"]
    assert {slug: summaries[f"run-{slug}"]["filters"]["complete"] for slug in RUNS} == {
        "alpha": True,
        "beta": True,
        "gamma": False,
        "delta": False,
        "epsilon": False,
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
    assert [
        RunSummary.model_validate(line).companion for line in summaries.values()
    ] == [
        COMMIT,
        COMMIT,
        None,
        None,
        None,
    ]


@pytest.mark.usefixtures("fresh_listings")
def test_the_rebuilt_turn_is_the_file_under_the_rule_put_after_the_system_turns(
    tmp_path: Path,
) -> None:
    """The comment is cut through its close and the breaks after it, every occurrence of the substring becomes the id of the file's position, nothing is appended, and the turn sits after a leading system turn and before the rest."""

    folder = written_folder(tmp_path)
    companion = Companion(**disk_declaration(folder))
    run = example_run("alpha")
    with_system = run.model_copy(
        update={
            "messages": [
                Message(
                    role="system",
                    text="Be brief.",
                    tool_calls=[],
                    kind="system",
                    provenance="recorded",
                ),
                *run.messages,
            ]
        }
    )

    opened, commit = opened_by(with_system, companion, "companion", "group 0 row 1")
    second, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 1")

    assert commit == COMMIT
    assert [(m.role, m.text) for m in opened.messages[:2]] == [
        ("system", "Be brief."),
        ("user", REBUILT["alpha"]),
    ]
    assert opened.messages[2:] == run.messages
    assert opened.problems == ()
    assert second.messages[0].text == REBUILT["beta"]
    assert opened_by(run, None, "log", "group 0 row 1") == (run, None)


@pytest.mark.usefixtures("fresh_listings")
def test_the_rebuilt_turn_carries_the_word_and_every_other_turn_is_recorded(
    tmp_path: Path,
) -> None:
    """The companion's turn alone says rebuilt, of the human kind; every turn an adapter yields says recorded, the companion declared or not; the word is written on each dumped message and a line that lacks it refused like any missing field."""

    folder = written_folder(tmp_path)
    companion = Companion(**disk_declaration(folder))

    opened, _ = opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")
    alone, _ = opened_by(example_run("alpha"), None, "log", "group 0 row 1")

    assert [(m.kind, m.provenance) for m in opened.messages] == [
        ("human", "rebuilt"),
        ("assistant", "recorded"),
        ("tool_result", "recorded"),
        ("assistant", "recorded"),
    ]
    assert [m.provenance for m in alone.messages] == ["recorded"] * 3
    assert json.loads(opened.messages[0].model_dump_json())["provenance"] == "rebuilt"
    with pytest.raises(ValueError, match="provenance"):
        Message.model_validate(
            {"role": "user", "text": "x", "tool_calls": [], "kind": "human"}
        )


@pytest.mark.usefixtures("fresh_listings")
def test_the_word_is_no_part_of_the_session_bytes_and_rebuilt_sits_in_its_two_places_alone(
    tmp_path: Path,
) -> None:
    """Two runs alike but for the word store the same session bytes, so no run id churns on it, as with the kind.

    A rebuilt word is admitted on the opening human turn and the closing assistant turn alone:
    another kind is refused by the message, another place by the run.
    """

    folder = written_folder(tmp_path)
    companion = Companion(**disk_declaration(folder))
    opened, _ = opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")
    recorded = [
        m.model_copy(update={"provenance": "recorded"}) for m in opened.messages
    ]

    assert session_bytes(opened.messages) == session_bytes(recorded)
    assert b"provenance" not in session_bytes(opened.messages)
    assert b"kind" not in session_bytes(opened.messages)

    with pytest.raises(
        ValueError,
        match="is rebuilt on a turn whose kind is neither human nor assistant",
    ):
        Message(
            role="system",
            text="x",
            tool_calls=[],
            kind="system",
            provenance="rebuilt",
        )

    with pytest.raises(
        ValueError,
        match="is rebuilt on a turn whose kind is neither human nor assistant",
    ):
        Message(
            role="user",
            text="x",
            tool_calls=[],
            kind="tool_result",
            provenance="rebuilt",
        )

    # The assistant's kind passes the message; the run refuses it anywhere but the closing turn.
    document = opened.model_dump()
    document["messages"][1]["provenance"] = "rebuilt"
    with pytest.raises(RefusalError) as misplaced:
        validated(document, Run)

    assert misplaced.value.problems() == [
        "messages.1.provenance: is rebuilt outside the opening human turn and the closing assistant turn"
    ]


def rebuilt_turn(role: str, kind: str, text: str = "x") -> dict[str, object]:
    """A message document carrying the rebuilt word."""

    return {
        "role": role,
        "text": text,
        "tool_calls": [],
        "kind": kind,
        "provenance": "rebuilt",
    }


def recorded_turn(role: str, kind: str, text: str = "x") -> dict[str, object]:
    """A message document carrying the recorded word."""

    return {
        "role": role,
        "text": text,
        "tool_calls": [],
        "kind": kind,
        "provenance": "recorded",
    }


@pytest.mark.parametrize(
    ("messages", "placement", "line"),
    [
        (
            [rebuilt_turn("assistant", "assistant"), recorded_turn("user", "human")],
            None,
            "messages.0.provenance: is rebuilt outside the opening human turn and the closing assistant turn",
        ),
        (
            [
                recorded_turn("user", "human"),
                rebuilt_turn("assistant", "assistant"),
                recorded_turn("tool", "tool_result"),
            ],
            None,
            "messages.1.provenance: is rebuilt outside the opening human turn and the closing assistant turn",
        ),
        (
            [
                recorded_turn("user", "human"),
                recorded_turn("assistant", "assistant"),
                rebuilt_turn("user", "human"),
            ],
            None,
            "messages.2.provenance: is rebuilt outside the opening human turn and the closing assistant turn",
        ),
        (
            [
                rebuilt_turn("user", "human"),
                recorded_turn("assistant", "assistant"),
                rebuilt_turn("user", "human"),
            ],
            None,
            "messages.2.provenance: is rebuilt outside the opening human turn and the closing assistant turn",
        ),
        (
            [rebuilt_turn("assistant", "assistant")],
            "nowhere",
            "messages.0.provenance: is rebuilt outside the opening human turn and the closing assistant turn",
        ),
        (
            [recorded_turn("user", "human"), rebuilt_turn("assistant", "assistant")],
            None,
            "answer_placement: closes on a rebuilt turn with no answer placement",
        ),
        (
            [recorded_turn("user", "human"), recorded_turn("assistant", "assistant")],
            "nowhere",
            "answer_placement: notes an answer placement with no rebuilt closing turn",
        ),
    ],
    ids=[
        "a rebuilt assistant turn at the opening",
        "a rebuilt assistant turn in the middle",
        "the closing turn rebuilt as the human",
        "a second rebuilt human turn",
        "a lone rebuilt assistant turn",
        "a rebuilt closing turn with no placement",
        "a placement with no rebuilt closing turn",
    ],
)
def test_a_rebuilt_turn_out_of_its_two_places_or_a_placement_out_of_step_is_refused_by_the_run(
    messages: list[dict[str, object]], placement: str | None, line: str
) -> None:
    """The run admits a rebuilt turn at the opening human turn and the closing assistant turn alone, by position, and notes an answer placement exactly when it closes on a rebuilt assistant turn.

    Each other shape is refused by its place and the rule's sentence, never a turn's words.
    """

    document = {
        **example_run("alpha").model_dump(),
        "messages": messages,
        "answer_placement": placement,
    }

    with pytest.raises(RefusalError) as refused:
        validated(document, Run)

    assert refused.value.problems() == [line]


@pytest.mark.usefixtures("fresh_listings")
def test_the_companion_s_opening_and_an_adapter_s_rebuilt_closing_coexist_and_an_adapter_s_opening_is_refused(
    tmp_path: Path,
) -> None:
    """A run the companion opened and an adapter closed on its stored answer carries two rebuilt turns, the first human and the last assistant, and stands.

    An adapter's run already carrying a rebuilt human turn is refused by position and kind under
    the log place and the companion place alike: the log carries its opening as recorded, and the
    companion builds its own.
    """

    folder = written_folder(tmp_path)
    companion = Companion(**disk_declaration(folder))
    run = example_run("alpha")
    closing = Message(**rebuilt_turn("assistant", "assistant", "42"))
    closed = run.model_copy(
        update={"messages": [*run.messages, closing], "answer_placement": "nowhere"}
    )
    opened, _ = opened_by(closed, companion, "companion", "group 0 row 1")

    both = validated(opened.model_dump(), Run)
    assert [m.provenance for m in both.messages] == [
        "rebuilt",
        *["recorded"] * len(run.messages),
        "rebuilt",
    ]
    assert (both.messages[0].kind, both.messages[-1].kind) == ("human", "assistant")

    adapter_opened = run.model_copy(
        update={"messages": [Message(**rebuilt_turn("user", "human")), *run.messages]}
    )
    with pytest.raises(CompanionError) as without:
        opened_by(adapter_opened, None, "log", "group 0 row 1")
    with pytest.raises(CompanionError) as declared:
        opened_by(adapter_opened, companion, "companion", "group 0 row 1")

    assert str(without.value) == (
        f"{run.source}: group 0 row 1: a rebuilt opening turn without a declared companion"
    )
    assert str(declared.value) == (
        f"{run.source}: group 0 row 1: a rebuilt opening turn the companion did not build"
    )


def test_a_source_declaring_the_record_place_opens_each_run_with_the_adapter_s_rebuilt_turn(
    tmp_path: Path,
) -> None:
    """Under the record place a run's opening human turn is the adapter's own, rebuilt from the record's field: the run is complete with one user turn, the record's question, no problem and no companion commit, and the funnel declares no companion.

    Before the place was declared, the join refused the turn as a rebuilt opening turn without a
    declared companion.
    """

    source = record_source_over(tmp_path, "record")

    funnel = survey(
        Options(
            source=source,
            out=tmp_path / "out",
            code=CODE,
            tokenizer="words",
            workers=2,
            hand_check=2,
        )
    )

    assert funnel.declared.companion is None
    assert funnel.problems == {}
    lines = (
        (tmp_path / "out" / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    )
    summaries = {json.loads(line)["source_id"]: json.loads(line) for line in lines}
    assert {
        name: (
            line["filters"]["complete"],
            line["human_turns"],
            line["problems"],
            "companion" in line,
        )
        for name, line in summaries.items()
    } == {
        "run-one": (True, 1, [], False),
        "run-two": (True, 1, [], False),
    }
    checks = (
        (tmp_path / "out" / "hand-check.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert sorted(json.loads(line)["human_turns"] for line in checks) == [
        ["Count the files."],
        ["Name the files."],
    ]


@pytest.mark.parametrize(
    ("place", "with_declared", "turns", "line"),
    [
        ("record", False, [rebuilt_turn("user", "human", PLANTED)], None),
        ("record", False, [], None),
        (
            "record",
            False,
            [recorded_turn("system", "system"), rebuilt_turn("user", "human", PLANTED)],
            "turn 1: a rebuilt human turn outside the record's opening position",
        ),
        (
            "record",
            True,
            [rebuilt_turn("user", "human", PLANTED)],
            "a companion declaration against the opener's place",
        ),
        (
            "log",
            False,
            [rebuilt_turn("user", "human", PLANTED)],
            "a rebuilt opening turn without a declared companion",
        ),
        ("log", True, [], "a companion declaration against the opener's place"),
        ("companion", False, [], "a companion declaration against the opener's place"),
    ],
    ids=[
        "record: the adapter's rebuilt turn first",
        "record: no rebuilt turn, the run as read",
        "record: the rebuilt turn after a system turn",
        "record: a companion declared",
        "log: a rebuilt opening turn",
        "log: a companion declared",
        "companion: none declared",
    ],
)
def test_each_opener_place_holds_the_run_and_the_declaration_to_its_rule_by_position_and_kind(
    place: OpenerPlace,
    with_declared: bool,
    turns: list[dict[str, object]],
    line: str | None,
    tmp_path: Path,
) -> None:
    """Under record the adapter's rebuilt human turn stands first and the run passes as read with no commit, a run without one too; one after a system turn, which the run's own contract admits at its opening, is refused by its position.

    Under log any rebuilt human turn is refused as before the place. A companion declared under
    log or record, or none under companion, is one declaration fault. No refusal carries the
    planted sentence the turn and the task hold.
    """

    companion = None
    if with_declared:
        companion = Companion(**disk_declaration(written_folder(tmp_path)))
    run = validated(
        {
            **example_run("alpha").model_dump(),
            "task": PLANTED,
            "messages": [*turns, *example_run("alpha").model_dump()["messages"]],
        },
        Run,
    )
    if line is None:
        assert opened_by(run, companion, place, "group 0 row 1") == (run, None)
        return

    with pytest.raises(CompanionError) as refused:
        opened_by(run, companion, place, "group 0 row 1")

    assert str(refused.value) == f"{NAME}: group 0 row 1: {line}"


@pytest.mark.parametrize(
    ("prep", "text", "expected"),
    [
        (PREP, "<!-- c -->\r\n\nSolve package.", "Solve T007."),
        (PREP, "Solve package.", "Solve T007."),
        (PREP, "<!-- never closed. Solve package.", "<!-- never closed. Solve T007."),
        (
            {**PREP, "replaced": None, "id_form": None},
            "<!-- c -->\nSolve package.",
            "Solve package.",
        ),
        (
            {**PREP, "strip_leading_comment": False, "replaced": None, "id_form": None},
            "<!-- c -->\nSolve package.",
            "<!-- c -->\nSolve package.",
        ),
    ],
    ids=[
        "a closed comment",
        "no comment",
        "a comment never closed",
        "no swap",
        "nothing declared",
    ],
)
def test_the_prep_rule_s_steps_apply_as_declared(
    prep: dict[str, object], text: str, expected: str
) -> None:
    """Each declared step applies and an undeclared one does not, with the position the id form counts."""

    declared_prep = repository_companion(
        host="disk",
        repository="x",
        revisions=REVISIONS,
        prep={**prep, "kind": "file", "path": PATH},
    ).opener.prep

    assert companions.prepared(text, 7, declared_prep) == expected


@pytest.mark.usefixtures("fresh_listings")
def test_two_listed_paths_sharing_a_slug_are_refused_by_their_positions_never_by_the_slug(
    tmp_path: Path,
) -> None:
    """A slug under two kind folders breaks the id's order: the listing refuses them by their positions in it, the contract's own guard, and no line carries the slug or a path."""

    folder = written_folder(
        tmp_path,
        {
            "tasks/DNA/alpha/instruction.md": "x",
            "tasks/RNA/alpha/instruction.md": "y",
            "tasks/RNA/beta/instruction.md": "z",
        },
    )
    companion = Companion(**disk_declaration(folder))

    with (
        pytest.raises(
            CompanionError,
            match=f"^{re.escape(f'{NAME}: companion listing: entries 1 and 2 share a slug')}$",
        ) as refused,
    ):
        opened_by(example_run("beta"), companion, "companion", "group 0 row 1")

    assert "alpha" not in str(refused.value)
    assert str(folder) not in str(refused.value)


@pytest.mark.usefixtures("fresh_listings")
def test_a_folder_that_is_not_there_or_a_file_that_cannot_be_read_is_a_counted_problem_by_kind(
    tmp_path: Path,
) -> None:
    """A missing folder is the house's word for it on every run of the process, a file that is no UTF-8 the reader's category, and neither carries a path or the slug."""

    companion = Companion(**disk_declaration(tmp_path / "missing"))

    opened, commit = opened_by(
        example_run("alpha"), companion, "companion", "group 0 row 1"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: companion listing: missing",),
        None,
    )
    assert opened.messages == example_run("alpha").messages

    folder = written_folder(tmp_path)
    (folder / COMMIT / "tasks/DNA/alpha/instruction.md").write_bytes(b"\xff\xfe")
    broken = Companion(**disk_declaration(folder))

    opened, commit = opened_by(
        example_run("alpha"), broken, "companion", "group 0 row 1"
    )

    assert (opened.problems, commit) == ((f"{companions.UNREAD}: invalid UTF-8",), None)
    assert str(folder) not in " ".join(opened.problems)


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (
            {"prep": {**PREP, "path": "tasks/*/instruction.md"}},
            "companion.opener.disk.prep.file.path: names the task slug in no component or in two",
        ),
        (
            {"prep": {**PREP, "path": "{task}/{task}/instruction.md"}},
            "companion.opener.disk.prep.file.path: names the task slug in no component or in two",
        ),
        (
            {"prep": {**PREP, "path": "{task_kind}/{task_kind}/{task}/instruction.md"}},
            "companion.opener.disk.prep.file.path: names the task kind in two components",
        ),
        (
            {"prep": {**PREP, "path": "tasks/{kind}/{task}/instruction.md"}},
            "companion.opener.disk.prep.file.path: names a placeholder other than the task slug and the task kind",
        ),
        (
            {"prep": {**PREP, "replaced": None}},
            "companion.opener.disk.prep.file.id_form: has an id form without the substring it replaces, or the substring without an id form",
        ),
        (
            {"prep": {**PREP, "id_form": "T{n:03d}"}},
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            {"prep": {**PREP, "id_form": "T{"}},
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            {"prep": {**PREP, "suffix": PLANTED}},
            f"companion.opener.disk.prep.file: {place_among(PREP, 'suffix')}: Extra inputs are not permitted",
        ),
        (
            {"revisions": [{"since": None, "commit": PLANTED}]},
            "companion.opener.disk.revisions.0.commit: String should match pattern '^[0-9a-f]{40}$'",
        ),
        (
            {"revisions": []},
            "companion.opener.disk.revisions: has no revision row",
        ),
        (
            {"revisions": [*REVISIONS, {"since": None, "commit": "1" * 40}]},
            "companion.opener.disk.revisions.1: has a dateless row after the first",
        ),
        (
            {
                "revisions": [
                    {"since": "2026-02-01T00:00:00Z", "commit": COMMIT},
                    {"since": "2026-01-01T00:00:00Z", "commit": "1" * 40},
                ]
            },
            "companion.opener.disk.revisions.1: has a row earlier than the one before it",
        ),
        (
            {
                "prep": {
                    "kind": "template",
                    "template": "x/{task}.txt",
                    "folder": "tasks/{task}",
                    "reads": ["a"],
                }
            },
            "companion.opener.disk.prep.template.template: has a template path holding a placeholder",
        ),
        (
            {
                "prep": {
                    "kind": "template",
                    "template": "x.txt",
                    "folder": "tasks",
                    "reads": ["a"],
                }
            },
            "companion.opener.disk.prep.template.folder: names the task slug in no component or in two",
        ),
        ({"host": PLANTED}, "companion.opener: union_tag_invalid under host"),
    ],
    ids=[
        "a path without the task component",
        "a path with two task components",
        "a path with two kind components",
        "a path with another placeholder",
        "an id form without its substring",
        "an id form with another placeholder",
        "an id form that is no format",
        "a suffix, which the part carries no field for",
        "a commit that is no commit",
        "a table of no row",
        "a dateless row after the first",
        "a row earlier than the one before",
        "a template path holding a placeholder",
        "a folder form without the task component",
        "a host that is none of the two",
    ],
)
def test_a_companion_declaration_outside_its_contract_is_refused_by_place_and_kind(
    change: dict[str, object], line: str, tmp_path: Path
) -> None:
    """Each refusal is one line naming the field's place and the rule's sentence, never the planted value."""

    declaration = opener_over(tmp_path, **change)

    with pytest.raises(RefusalError) as refused:
        source_over(tmp_path, declaration)

    assert refused.value.problems() == [line]
    assert PLANTED not in str(refused.value)


def test_a_declaration_without_a_companion_writes_the_bytes_it_wrote_before_the_field() -> (
    None
):
    """Every pinned funnel and summary from before the field stays byte for byte: a Declared without a companion dumps no companion key and reads back from a record without one."""

    before = '{"subsets":[],"field_filters":{},"skip_files":[],"model":null}'
    record = Declared.model_validate_json(before)

    assert record.companion is None
    assert record.model_dump_json() == before
    assert "companion" not in record.model_dump()
    assert (
        Declared.model_validate(
            {"subsets": [], "field_filters": {}, "skip_files": [], "model": None}
        )
        == record
    )

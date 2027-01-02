"""The survey's shared reading rules over the example sources.

A healed, an unread and a model-less row, an empty file, the private list's reach, the class scrub
over a stored text field, a list that empties a field, the complete and setting rules over
hand-built runs, the contract, the role check and the grading check at the row's boundary, the
shared check's problems reaching every run from the check alone, the tier word recorded, and
every registry location pinned to one commit.
"""

import ast
import json
import re
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.contracts import place_among
from helpers.survey import CHATS, DATA, ISSUES, JSONL_READER, PINNED, SCORED

from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.hub import HubCommit
from thirdviewbench.contracts.survey.run import EndKind, Message, Run, ToolCall
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.refilter import refilter
from thirdviewbench.data.survey.rules.filters import complete, setting_fits
from thirdviewbench.data.survey.rules.rules import (
    FUNNEL_ORDER,
    NO_SCORE,
    not_failed,
    passes,
)
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources import records
from thirdviewbench.data.survey.sources.formats import hub
from thirdviewbench.data.survey.sources.records import (
    ARGUMENTS_MALFORMED,
    MESSAGE_WITHOUT_CONTENT,
    Contentless,
    RowShapeError,
    Unparsed,
    chat_source,
    graded,
    run_named,
    turns_of,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.testing import OUTPUTS, options_of, rows_of, summaries_in, written

# A sentence a row plants where a key or a value belongs: the refusals name its place, never these words.
PLANTED = "a sentence the row planted"

# A figure a run plants as its score: a refusal over the score names the field and the word, never this.
PLANTED_SCORE = 0.123456

# The contract's refusal of a score past its bound, by the field and the bound, the problem the row then carries.
SCORE_PAST_ONE = "score: Input should be less than or equal to 1"

# The sources package, whose modules the two censuses over the shared check read, and the check's own module, the one that names its words and builds no run.
SOURCES_FOLDER = Path(records.__file__).parent
CHECK_MODULE = Path(records.__file__)

# The problem words the shared check derives from a reader's marks on the turns: a reader or an adapter names neither, so the check is their one source.
CHECK_WORDS = frozenset({"MESSAGE_WITHOUT_CONTENT", "ARGUMENTS_MALFORMED"})

# The names a run is built under in an adapter, whose messages must come from the check.
RUN_BUILDERS = frozenset({"Run", "run_named"})

# The check's entry points, bare or as the records module's attribute: a format reader's own turns_of hands turns, not messages, and is no entry.
CHECK_ENTRIES = frozenset({"turns_of", "mapping_turns"})
CHECK_MODULE_NAME = "records"


def check_words_named(tree: ast.AST) -> list[str]:
    """The check's words a module names, as a name, an attribute or an imported name, sorted."""

    named = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in CHECK_WORDS:
            named.add(node.id)
        if isinstance(node, ast.Attribute) and node.attr in CHECK_WORDS:
            named.add(node.attr)
        if isinstance(node, ast.ImportFrom):
            named.update(
                alias.name for alias in node.names if alias.name in CHECK_WORDS
            )

    return sorted(named)


def check_entry(func: ast.expr) -> bool:
    """Whether a called name is the shared check's entry: turns_of or mapping_turns, bare or under the records module."""

    if isinstance(func, ast.Name):
        return func.id in CHECK_ENTRIES

    return (
        isinstance(func, ast.Attribute)
        and func.attr in CHECK_ENTRIES
        and isinstance(func.value, ast.Name)
        and func.value.id == CHECK_MODULE_NAME
    )


def from_the_check(value: ast.expr, bound: dict[str, list[ast.expr]]) -> bool:
    """Whether a messages argument is the shared check's result: a call to one of its entries, or a name every assignment of the function binds to one."""

    if isinstance(value, ast.Call):
        return check_entry(value.func)

    if not isinstance(value, ast.Name) or value.id not in bound:
        return False

    return all(from_the_check(assigned, {}) for assigned in bound[value.id])


def bindings_of(function: ast.AST) -> dict[str, list[ast.expr]]:
    """Every value a function binds to each name by a plain or an annotated assignment, in order."""

    bound: dict[str, list[ast.expr]] = {}
    for node in ast.walk(function):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and node.value is not None:
                bound.setdefault(target.id, []).append(node.value)

    return bound


def messages_given(function: ast.AST) -> list[tuple[int, ast.expr]]:
    """Each Run or run_named call of the function with the value it gives for messages, by line."""

    given = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in RUN_BUILDERS:
            continue
        given += [(node.lineno, k.value) for k in node.keywords if k.arg == "messages"]

    return given


def runs_built_around_the_check(tree: ast.AST) -> list[int]:
    """The lines of a module's Run and run_named calls whose messages do not come from turns_of, in order."""

    return [
        line
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        for bound in (bindings_of(function),)
        for line, value in messages_given(function)
        if not from_the_check(value, bound)
    ]


def healed_run_of(row: dict[str, object]) -> Run:
    """The example issues' run with two named problems reported on the first row alone, one of them twice, as an adapter that healed a row would report: a module-level function, so a worker can unpickle it."""

    run = ISSUES.run_of(row)
    if row["trajectory_id"] == "run-0001":
        return run.model_copy(
            update={
                "problems": ("tool call not json", "tool call not json", "stray marker")
            }
        )

    return run


def model_less_run_of(row: dict[str, object]) -> Run:
    """The example issues' run with no session model recorded, as a source that names none would give it: a module-level function, so a worker can unpickle it."""

    return ISSUES.run_of(row).model_copy(update={"session_model": None})


def unread_run_of(row: dict[str, object]) -> Run:
    """The example issues' run for every row but the fourth, the sole run of its task, which stands as a row the adapter could not read: an empty run of zero turns carrying the problem, as the rule's second clause has it."""

    run = ISSUES.run_of(row)
    if row["trajectory_id"] == "run-0004":
        return run.model_copy(
            update={"messages": [], "problems": ("log format not read",)}
        )

    return run


def empty_scoreless_run_of(row: dict[str, object]) -> Run:
    """The example scored source's run for every row but the scoreless fourth, which stands as a record its adapter read whole to no turn, as a trajectory of no steps does: zero turns, its problem named, its score None.

    A module-level function, so a worker can unpickle it.
    """

    run = SCORED.run_of(row)
    if row["trajectory_id"] != "run-0004":
        return run

    return run.model_copy(update={"messages": [], "problems": ("log format not read",)})


def opener_only_run_of(row: dict[str, object]) -> Run:
    """The example issues' run for every row but the fourth, the sole run of its task, which stands as a record the harness closed before the model spoke: its opening human turn alone, ended under the source's own end.

    The opener stays as read, since a rebuilt one needs a companion this source declares none
    of. A module-level function, so a worker can unpickle it.
    """

    run = ISSUES.run_of(row)
    if row["trajectory_id"] != "run-0004":
        return run

    opener = next(message for message in run.messages if message.kind == "human")

    return run.model_copy(
        update={"messages": [opener], "ended": True, "end_kind": "source_end"}
    )


@pytest.mark.parametrize("by", ["survey", "refilter"])
def test_a_healed_row_is_kept_counted_once_per_name_and_never_filtered(
    by: str, tmp_path: Path
) -> None:
    """A row its adapter kept with named problems passes as a run, its summary naming each problem once and funnel.json counting it once per name over runs in, fresh and under --refilter alike, the pool unchanged: a recorded signal, never a filter."""

    source = ISSUES.name
    options = options_of(PINNED, source, tmp_path)
    options = replace(options, source=replace(options.source, run_of=healed_run_of))
    (tmp_path / "clean").mkdir()
    clean = survey(options_of(PINNED, source, tmp_path / "clean"))

    funnel = (
        survey(options) if by == "survey" else (survey(options), refilter(options))[1]
    )

    summaries = {
        summary.source_id: summary
        for summary in summaries_in(options.out / "summaries.jsonl")
    }
    assert summaries["run-0001"].problems == ("tool call not json", "stray marker")
    assert all(
        summary.problems == ()
        for name, summary in summaries.items()
        if name != "run-0001"
    )
    assert funnel.problems == {"tool call not json": 1, "stray marker": 1}
    assert funnel.after == clean.after
    assert funnel.runs_out == clean.runs_out


def test_an_unread_row_stands_as_an_empty_run_that_complete_filters(
    tmp_path: Path,
) -> None:
    """A row the adapter could not read is kept as an empty run carrying its problem: the funnel counts the name over runs in, the summary has zero turns and fails complete whatever else it carries, so it never reaches the pool or a tier."""

    source = ISSUES.name
    options = options_of(PINNED, source, tmp_path)
    options = replace(options, source=replace(options.source, run_of=unread_run_of))
    (tmp_path / "clean").mkdir()
    clean = survey(options_of(PINNED, source, tmp_path / "clean"))
    was = {
        s.source_id: s
        for s in summaries_in(tmp_path / "clean" / "out" / "summaries.jsonl")
    }

    funnel = survey(options)

    summaries = {s.source_id: s for s in summaries_in(options.out / "summaries.jsonl")}
    unread = summaries["run-0004"]
    assert was["run-0004"].filters.complete and passes(was["run-0004"], FUNNEL_ORDER)
    assert (unread.turns, unread.problems, unread.filters.complete) == (
        0,
        ("log format not read",),
        False,
    )
    assert not passes(unread, FUNNEL_ORDER)
    assert funnel.problems == {"log format not read": 1}
    assert (funnel.runs_in, funnel.after["complete"]) == (
        clean.runs_in,
        clean.after["complete"] - 1,
    )
    assert unread.raw_session_sha256 not in {
        s.raw_session_sha256 for s in summaries.values() if passes(s, FUNNEL_ORDER)
    }


@pytest.mark.parametrize("by", ["survey", "refilter"])
def test_a_run_that_ended_with_no_assistant_turn_fails_complete_and_is_counted_by_that_want(
    by: str, tmp_path: Path
) -> None:
    """A record the harness closed before the model spoke is no benchmark item under the source's own end: its summary names the want, funnel.json counts it, fresh and under --refilter alike, and the run leaves the complete stage and the pool."""

    source = ISSUES.name
    options = options_of(PINNED, source, tmp_path)
    options = replace(
        options, source=replace(options.source, run_of=opener_only_run_of)
    )
    (tmp_path / "clean").mkdir()
    clean = survey(options_of(PINNED, source, tmp_path / "clean"))

    funnel = (
        survey(options) if by == "survey" else (survey(options), refilter(options))[1]
    )

    summaries = {s.source_id: s for s in summaries_in(options.out / "summaries.jsonl")}
    closed = summaries["run-0004"]
    assert (
        closed.turns,
        closed.end_kind,
        closed.problems,
        closed.filters.complete,
    ) == (
        1,
        "source_end",
        ("ended with no assistant turn",),
        False,
    )
    assert funnel.problems == {"ended with no assistant turn": 1}
    assert (funnel.runs_in, funnel.after["complete"]) == (
        clean.runs_in,
        clean.after["complete"] - 1,
    )
    assert closed.raw_session_sha256 not in {
        s.raw_session_sha256 for s in summaries.values() if passes(s, FUNNEL_ORDER)
    }


def test_a_run_without_a_recorded_model_names_the_problem_and_is_counted(
    tmp_path: Path,
) -> None:
    """An agentic run whose source records no model passes with the problem named on its summary and counted once per run in funnel.json, so the pool stays and the gap stays visible."""

    source = ISSUES.name
    options = options_of(PINNED, source, tmp_path)
    options = replace(options, source=replace(options.source, run_of=model_less_run_of))

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    assert {summary.problems for summary in summaries} == {
        ("session model not recorded by the source",)
    }
    assert funnel.problems == {
        "session model not recorded by the source": len(summaries)
    }
    assert funnel.runs_out > 0


def test_a_source_whose_tier_is_private_is_kept_and_marked(
    tmp_path: Path,
) -> None:
    """The tier word is recorded on every summary and never a filter: the chat rows under a source of the private tier give the same funnel and tier private throughout."""

    source = CHATS.name
    options = options_of(PINNED, source, tmp_path)
    record = options.source.record.root
    options = replace(
        options,
        source=replace(
            options.source,
            record=chat_source(record.source_url, record.license, "private"),
        ),
    )

    funnel = survey(options)

    expected = json.loads(written(DATA / source, "funnel.json"))
    assert funnel.after == expected["after"]
    assert {s.tier for s in summaries_in(options.out / "summaries.jsonl")} == {
        "private"
    }


def test_an_empty_file_surveys_to_empty_outputs(tmp_path: Path) -> None:
    """A valid file with no rows is a survey of nothing, not a crash: zero runs in and out, its one empty group read, the six outputs written."""

    source = ISSUES.name
    options = options_of(PINNED, source, tmp_path)
    empty = tmp_path / "empty.parquet"
    pq.write_table(
        pa.Table.from_pylist(rows_of(PINNED, source)).schema.empty_table(), empty
    )
    options = replace(
        options, source=replace(options.source, entries=(FileEntry(path=str(empty)),))
    )

    funnel = survey(options)

    assert (funnel.runs_in, funnel.runs_out, funnel.row_groups_read) == (0, 0, 1)
    assert all((options.out / name).exists() for name in OUTPUTS)
    assert funnel.after == dict.fromkeys(funnel.after, 0)


def test_the_private_list_reaches_the_identifiers_but_not_the_source_id(
    tmp_path: Path,
) -> None:
    """A name in the list must go from the task, the kind and the repository and count with the run's replacements, while the source id stays the dataset's own and the list's folder stays out of the settings."""

    source = ISSUES.name
    scrub_list = tmp_path / "names.tsv"
    scrub_list.write_text("example-org\t<org>\nrun-0001\t<name>\n", encoding="utf-8")
    options = options_of(PINNED, source, tmp_path, scrub_list=scrub_list)

    funnel = survey(options)

    first = summaries_in(options.out / "summaries.jsonl")[0]
    assert (first.source_id, first.task, first.repository) == (
        "run-0001",
        "<org>__alpha-1",
        "<org>/alpha",
    )
    assert first.scrub.listed == 2
    assert funnel.settings.scrub_list == "names.tsv"


def test_a_stored_task_text_passes_the_scrub_and_comes_out_as_written(
    tmp_path: Path,
) -> None:
    """The task text goes through the one scrub every stored text field does, with scrub_clean meaning what it says: a task naming nothing the classes rewrite comes out as written, the class counters at zero and the row clean."""

    source = CHATS.name
    rows = rows_of(PINNED, source)
    rows[0] = {**rows[0], "task": "write to the orchard mailbox about chat-0001"}
    path = tmp_path / "task.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    options = options_of(PINNED, source, tmp_path)
    options = replace(
        options,
        source=replace(
            options.source, entries=(FileEntry(path=str(path)),), reader=JSONL_READER
        ),
    )

    survey(options)

    first = summaries_in(options.out / "summaries.jsonl")[0]
    assert first.task == "write to the orchard mailbox about chat-0001"
    assert (first.scrub.emails, first.scrub.home_paths, first.filters.scrub_clean) == (
        0,
        0,
        True,
    )


def refused(problem: str) -> str:
    """The refusal the scrub boundary gives for a row the list left outside the contract, as a pattern of the whole line.

    By source and the row's position in its group, never its source id, which a source may build
    from a listed path, the renderer's problem after it.
    """

    message = f"{ISSUES.name}: group 0 row 0: the scrub left the row outside the contract: {problem}"

    return f"^{re.escape(message)}$"


def test_a_list_that_empties_the_session_model_is_refused_by_the_contract(
    tmp_path: Path,
) -> None:
    """A deletion or a one-space replacement in the list that leaves a run's model, repository or task blank must be refused by source and the row's position.

    The contract says none is ever blank, so the row never passes as a model of no name, one
    repository or one task. The refusal names the field and the rule as the renderer writes them,
    never the value the list left, and never a list of fields of its own.
    """

    source = ISSUES.name
    scrub_list = tmp_path / "names.tsv"
    options = options_of(PINNED, source, tmp_path, scrub_list=scrub_list)
    left = (
        (
            "example-model-a\t\n",
            "session_model: String should have at least 1 character",
        ),
        (
            "example-org/alpha\t\n",
            "repository: String should have at least 1 character",
        ),
        ("example-org/alpha\t \n", "repository: String should match pattern '\\S'"),
        ("example-org__alpha-1\t \n", "task: String should match pattern '\\S'"),
    )
    for line, problem in left:
        scrub_list.write_text(line, encoding="utf-8")
        with pytest.raises(ValueError, match=refused(problem)):
            survey(options)

    with pytest.raises(ValueError, match="session_model"):
        RunSummary.model_validate(
            {
                **summaries_in(DATA / source / "summaries.jsonl")[0].model_dump(),
                "session_model": "",
            }
        )


def a_run(
    setting: str,
    messages: list[Message],
    ended: bool = True,
    end_kind: EndKind = "final_report",
) -> Run:
    """A hand-built run of the setting, for the rules that read the turns alone."""

    session_model = None
    if setting == "agentic":
        session_model = "example-model"

    return Run(
        source="example",
        source_id="r",
        pillar="chat" if setting == "chat" else "coding",
        session_model=session_model,
        repository=None,
        task="t",
        task_kind="k",
        language="en",
        verifiable=True,
        resolved=None,
        ended=ended,
        end_kind=end_kind,
        messages=messages,
    )


@pytest.mark.parametrize(
    ("setting", "messages", "ended", "is_complete", "fits"),
    [
        (
            "chat",
            [
                Message(role="user", kind="human", provenance="recorded", text="hi"),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="hello",
                ),
            ],
            True,
            True,
            True,
        ),
        (
            "chat",
            [Message(role="user", kind="human", provenance="recorded", text="hi")],
            True,
            False,
            True,
        ),
        (
            "chat",
            [
                Message(role="user", kind="human", provenance="recorded", text="hi"),
                Message(
                    role="tool", kind="tool_result", provenance="recorded", text="x"
                ),
                Message(role="user", kind="human", provenance="recorded", text="again"),
            ],
            True,
            False,
            False,
        ),
        (
            "chat",
            [
                Message(role="user", kind="human", provenance="recorded", text="hi"),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="  \n",
                ),
            ],
            True,
            False,
            True,
        ),
        (
            "agentic",
            [
                Message(
                    role="user", kind="human", provenance="recorded", text="fix it"
                ),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="",
                    tool_calls=[ToolCall(name="run", arguments={})],
                ),
                Message(
                    role="tool", kind="tool_result", provenance="recorded", text="ok"
                ),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="Done: summary.",
                ),
            ],
            True,
            True,
            True,
        ),
        (
            "agentic",
            [
                Message(
                    role="user", kind="human", provenance="recorded", text="fix it"
                ),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="",
                    tool_calls=[ToolCall(name="run", arguments={})],
                ),
                Message(
                    role="tool", kind="tool_result", provenance="recorded", text="ok"
                ),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="   ",
                ),
            ],
            True,
            False,
            True,
        ),
        (
            "agentic",
            [
                Message(
                    role="user", kind="human", provenance="recorded", text="fix it"
                ),
                Message(
                    role="assistant",
                    kind="assistant",
                    provenance="recorded",
                    text="Done.",
                ),
            ],
            False,
            False,
            False,
        ),
    ],
    ids=[
        "chat-whole",
        "chat-lone-user",
        "chat-with-tool-turn",
        "chat-blank-reply",
        "agentic-whole",
        "agentic-blank-report",
        "agentic-not-ended-no-calls",
    ],
)
def test_complete_and_setting_read_the_turns_as_the_rules_say(
    setting: str,
    messages: list[Message],
    ended: bool,
    is_complete: bool,
    fits: bool,
) -> None:
    """A lone user turn, a chat with a tool turn, and a blank reply must not pass as complete, and a tool turn must not fit a chat: each row is one shape of run."""

    run = a_run(setting, messages, ended)

    assert (complete(run), setting_fits(run)) == (is_complete, fits)


# An agentic run that ends on a tool result after a call: the shape a harness leaves when its own record holds the end.
TOOL_ENDING = [
    Message(role="user", kind="human", provenance="recorded", text="fix it"),
    Message(
        role="assistant",
        kind="assistant",
        provenance="recorded",
        text="Submitting.",
        tool_calls=[ToolCall(name="run", arguments={})],
    ),
    Message(role="tool", kind="tool_result", provenance="recorded", text="ok"),
]


@pytest.mark.parametrize(
    ("ended", "end_kind", "is_complete"),
    [
        (True, "source_end", True),
        (True, "final_report", False),
        (False, "source_end", False),
        (False, "final_report", False),
    ],
    ids=[
        "ended-by-the-source",
        "ended-but-no-report",
        "the-source-says-no-end",
        "not-ended-no-report",
    ],
)
def test_a_tool_ending_run_is_complete_under_the_source_end_it_declares_and_ended_alone(
    ended: bool, end_kind: EndKind, is_complete: bool
) -> None:
    """The same tool-ending turns pass as complete only when the adapter declared the source's own end and the source recorded one: under final_report the closing call keeps refusing them, and no kind passes a run the source says never ended."""

    run = a_run("agentic", TOOL_ENDING, ended, end_kind)

    assert complete(run) == is_complete


# The opening human turn alone, rebuilt as a record-built opener is: what a record holds when the harness closed the run before the model spoke.
OPENER = Message(role="user", kind="human", provenance="rebuilt", text="fix it")

# One assistant turn after it, a call the source's own end state closes on.
ONE_ASSISTANT_TURN = Message(
    role="assistant",
    kind="assistant",
    provenance="recorded",
    text="Submitting.",
    tool_calls=[ToolCall(name="run", arguments={})],
)


@pytest.mark.parametrize(
    ("messages", "end_kind", "is_complete"),
    [
        ([OPENER], "source_end", False),
        ([OPENER.model_copy(update={"provenance": "recorded"})], "source_end", False),
        ([OPENER, ONE_ASSISTANT_TURN], "source_end", True),
        ([OPENER], "final_report", False),
    ],
    ids=[
        "rebuilt-opener-alone-under-source-end",
        "recorded-opener-alone-under-source-end",
        "one-assistant-turn-under-source-end",
        "opener-alone-under-final-report",
    ],
)
def test_a_run_with_no_assistant_turn_is_never_complete_whatever_end_it_declares(
    messages: list[Message], end_kind: EndKind, is_complete: bool
) -> None:
    """A private assistant source's record with a rebuilt opening turn alone, an empty call list and a status meaning the harness ended the run read complete under source_end: a record with no model turn is no benchmark item under either kind.

    The source's end waives the final report, never the model's presence, and one assistant turn
    passes.
    """

    run = a_run("agentic", messages, True, end_kind)

    assert complete(run) == is_complete


# A run's fields as the contract takes them, which each refusal case changes in one place.
RUN_FIELDS: dict[str, object] = {
    "source": "example",
    "source_id": "r1",
    "pillar": "coding",
    "session_model": "example-model",
    "repository": None,
    "task": "t",
    "task_kind": "k",
    "language": "en",
    "verifiable": True,
    "resolved": None,
    "ended": True,
    "end_kind": "final_report",
    "messages": [
        Message(role="user", kind="human", provenance="recorded", text="a probe string")
    ],
}


@pytest.mark.parametrize(
    ("overrides", "problems"),
    [
        ({"source_id": ""}, "source_id: String should have at least 1 character"),
        ({"pillar": "chat", "session_model": "example-model"}, "value_error"),
        (
            {"pillar": "chat", "session_model": None, "end_kind": "source_end"},
            "value_error",
        ),
        (
            {PLANTED: True},
            f"{place_among(RUN_FIELDS, PLANTED)}: Extra inputs are not permitted",
        ),
        (
            {"pillar": PLANTED},
            "pillar: Input should be 'coding', 'research', 'data', 'assistant' or 'chat'",
        ),
        (
            {"end_kind": PLANTED},
            "end_kind: Input should be 'final_report' or 'source_end'",
        ),
        (
            {"source_id": "", "task": " "},
            "source_id: String should have at least 1 character; task: String should match pattern '\\S'",
        ),
        ({"score": 1.5}, SCORE_PAST_ONE),
        ({"score": -0.25}, "score: Input should be greater than or equal to 0"),
        ({"score": True}, "score: Input should be a valid number"),
        ({"score": "0.99"}, "score: Input should be a valid number"),
        ({"score": float("inf")}, "score: Input should be a finite number"),
    ],
    ids=[
        "empty-id",
        "model-on-a-chat",
        "source-end-on-a-chat",
        "a-planted-key",
        "a-planted-pillar",
        "a-planted-end-kind",
        "two-fields",
        "a-score-past-one",
        "a-score-below-zero",
        "a-score-as-a-bool",
        "a-score-in-quotes",
        "a-score-not-finite",
    ],
)
def test_a_run_outside_the_contract_is_refused_by_row_without_its_values(
    overrides: dict[str, object], problems: str
) -> None:
    """A row the contract refuses names the source, the row and every problem as the renderer writes it, never the run's text: a field by its name, a planted key by its place among the keys, a rule over the whole record by its error's type."""

    fields = {**RUN_FIELDS, **overrides}

    message = f"example: row 1: {problems}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as refused_run:
        run_named("example", 1, **fields)

    assert "probe" not in str(refused_run.value)
    assert PLANTED not in str(refused_run.value)


def test_a_role_outside_the_setting_is_refused_by_the_turn_s_position_never_its_text() -> (
    None
):
    """A role outside the setting's roles names the turn by its position among the row's turns and the roles the setting takes, never the role's own text, which a row may fill with a sentence."""

    turns = [("user", "hi", ()), (PLANTED, "x", ())]
    message = "example: row 1: turn 1: role is none of system, user, assistant"

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as refused_turn:
        turns_of(turns, "chat", "example", 1)

    assert PLANTED not in str(refused_turn.value)


@pytest.mark.parametrize(
    ("grading", "resolved", "score", "problem"),
    [
        ("pass_fail", True, None, None),
        ("pass_fail", None, None, None),
        ("fractional", None, PLANTED_SCORE, None),
        ("none", None, None, None),
        ("fractional", None, None, None),
        (
            "fractional",
            True,
            PLANTED_SCORE,
            "resolved is a verdict under the fractional grading",
        ),
        (
            "pass_fail",
            True,
            PLANTED_SCORE,
            "score is a figure under the pass_fail grading",
        ),
        ("none", None, PLANTED_SCORE, "score is a figure under the none grading"),
        ("none", False, None, "resolved is a verdict under the none grading"),
    ],
    ids=[
        "a verdict under pass_fail",
        "no verdict under pass_fail",
        "a score under fractional",
        "nothing under none",
        "no score under fractional",
        "a verdict under fractional",
        "a score under pass_fail",
        "a score under none",
        "a verdict under none",
    ],
)
def test_a_run_is_held_to_its_source_s_grading_by_the_field_and_the_word_never_the_value(
    grading: str, resolved: bool | None, score: float | None, problem: str | None
) -> None:
    """The worker's one check: under pass_fail a run carries no score, under fractional no verdict and a score or none, under none neither.

    A run outside its word is refused naming the source, the field and the word, never the figure;
    one inside it passes as it is, a fractional run the source left no figure for among them, by
    the hub's ruling.
    """

    run = ISSUES.run_of(rows_of(PINNED, "example-issues")[0]).model_copy(
        update={"resolved": resolved, "score": score}
    )

    if problem is None:
        assert graded(run, grading, "example") is run
        return

    message = f"example: {problem}"
    with pytest.raises(RowShapeError, match=f"^{re.escape(message)}$") as refused:
        graded(run, grading, "example")

    assert str(PLANTED_SCORE) not in str(refused.value)


def test_a_fourth_grading_word_fails_the_worker_s_check_and_the_resolved_stage() -> (
    None
):
    """A word added to the Literal without its branch passes no run silently: the worker's check and the resolved stage's rule both end on assert_never, so the match stays exhaustive by construction."""

    run = ISSUES.run_of(rows_of(PINNED, "example-issues")[0])

    with pytest.raises(AssertionError):
        graded(run, "ranked", "example")
    with pytest.raises(AssertionError):
        not_failed(None, "ranked")


def test_a_scored_source_s_row_without_a_score_is_read_with_the_fact_and_a_score_past_one_refused(
    tmp_path: Path,
) -> None:
    """Under a fractional grading a row the source left no figure for is read as any other, its score None, resolved unknown and the fact counted once on the run and in funnel.json, by the hub's ruling.

    A score past 1 is the contract's refusal by the field and the bound, an unread run at the
    worker's position, and no line carries the figure.

    The scoreless row once stood as an unread run, its turns lost.
    """

    options = options_of(PINNED, "example-scored", tmp_path)

    funnel = survey(options)

    summaries = {s.source_id: s for s in summaries_in(options.out / "summaries.jsonl")}
    scoreless = summaries["run-0004"]
    assert (scoreless.score, scoreless.resolved, scoreless.facts) == (
        None,
        None,
        {NO_SCORE: 1},
    )
    assert scoreless.turns and scoreless.filters.complete and not scoreless.problems
    (past_one,) = [s for s in summaries.values() if s.problems == (SCORE_PAST_ONE,)]
    assert re.fullmatch(r"group \d+ row \d+", past_one.source_id)
    assert (past_one.turns, past_one.filters.complete, past_one.score) == (
        0,
        False,
        None,
    )
    assert past_one.facts == {}
    assert (funnel.problems, funnel.facts) == ({SCORE_PAST_ONE: 1}, {NO_SCORE: 1})
    assert [s.score for s in summaries.values() if s.turns] == [0.4, 0.9, 0.7, None]
    assert all(s.resolved is None for s in summaries.values())
    for name in ("summaries.jsonl", "funnel.json"):
        assert "1.5" not in written(options.out, name), name


def test_a_read_record_of_no_turns_carries_the_scoreless_fact_and_the_unread_placeholder_none(
    tmp_path: Path,
) -> None:
    """Read is the record's own kind, never its turn count: a scoreless record read whole to no turn carries the fact under fractional, fresh and under --refilter, while the worker's placeholder for an unread row, of the unread kind, carries none.

    The fact once followed the turn count, so a read empty record lacked it.
    """

    options = options_of(PINNED, "example-scored", tmp_path)
    options = replace(
        options, source=replace(options.source, run_of=empty_scoreless_run_of)
    )

    fresh = survey(options)
    again = refilter(options)

    summaries = {s.source_id: s for s in summaries_in(options.out / "summaries.jsonl")}
    empty = summaries["run-0004"]
    assert (empty.turns, empty.task_kind, empty.score, empty.facts) == (
        0,
        "issue",
        None,
        {NO_SCORE: 1},
    )
    (placeholder,) = [s for s in summaries.values() if s.problems == (SCORE_PAST_ONE,)]
    assert (placeholder.turns, placeholder.task_kind, placeholder.facts) == (
        0,
        "unread",
        {},
    )
    assert fresh.facts == again.facts == {NO_SCORE: 1}


def test_the_shared_check_hands_the_run_the_problems_it_found_in_the_turns_each_once() -> (
    None
):
    """A reader marks what it healed on the turn, a Contentless text or Unparsed arguments, and records nothing itself: the shared check derives the two words once each for the row.

    The run takes them beside the adapter's own at its admission, each name once, and the stored
    message carries the plain text, the marks gone. The same turns as plain text carry neither
    word: a null content read as an empty text and a bare command string are the column's own
    values, as a span reader or a custom tool call writes them. A run read back from its stored
    line keeps the problems as written.
    """

    marked = [
        ("user", "fix it", []),
        (
            "assistant",
            Contentless(),
            [("bash", Unparsed("{")), ("bash", Unparsed("run"))],
        ),
        ("tool", "ok", []),
        ("assistant", Contentless("Declined"), []),
    ]
    plain = [
        ("user", "fix it", []),
        ("assistant", "", [("bash", "{"), ("bash", "run")]),
        ("tool", "ok", []),
        ("assistant", "Declined", []),
    ]

    checked = turns_of(marked, "coding", "example")
    run = run_named(
        "example",
        None,
        source="example",
        source_id="r",
        pillar="coding",
        session_model="example-model",
        repository=None,
        task="t",
        task_kind="k",
        language="en",
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=checked,
        problems=("own", MESSAGE_WITHOUT_CONTENT),
    )

    assert checked.problems == (MESSAGE_WITHOUT_CONTENT, ARGUMENTS_MALFORMED)
    assert run.problems == ("own", MESSAGE_WITHOUT_CONTENT, ARGUMENTS_MALFORMED)
    assert run.messages == list(checked)
    assert [type(call.arguments) for call in run.messages[1].tool_calls] == [str, str]
    assert [type(message.text) for message in run.messages] == [str] * 4
    assert turns_of(plain, "coding", "example").problems == ()
    assert Run.model_validate_json(run.model_dump_json()).problems == run.problems


class ByIndex:
    """A sequence of the old protocol, __getitem__ alone, which pydantic reads for a tuple as it reads an iterator."""

    def __init__(self, items: list[str]) -> None:
        self.items = items

    def __getitem__(self, index: int) -> str:
        return self.items[index]


# The forms pydantic admits for the problems field, each carrying the adapter's one problem.
ADMITTED_FORMS = {
    "a tuple": ("own",),
    "a list with a repeat": ["own", "own"],
    "a set": {"own"},
    "an iterator": iter(["own"]),
    "a generator": (word for word in ["own"]),
    "a sequence by index alone": ByIndex(["own"]),
}

# The forms the field refuses as no tuple, with the kind pydantic says, and an entry it refuses as no text.
REFUSED_FORMS = {
    "a mapping": ({"example-marker": 0}, "problems: Input should be a valid tuple"),
    "an empty bytearray": (bytearray(), "problems: Input should be a valid tuple"),
    "a text": ("own", "problems: Input should be a valid tuple"),
    "a null": (None, "problems: Input should be a valid tuple"),
    "an entry that is no text": (
        [{"planted": PLANTED}],
        "problems.0: Input should be a valid string",
    ),
}


def checked_fields() -> dict[str, object]:
    """The fields of a run whose messages the shared check marked twice, for the admission pins."""

    return {
        "source": "example",
        "source_id": "r",
        "pillar": "coding",
        "session_model": "example-model",
        "repository": None,
        "task": "t",
        "task_kind": "k",
        "language": "en",
        "verifiable": True,
        "resolved": None,
        "ended": True,
        "end_kind": "final_report",
        "messages": turns_of(
            [
                ("user", "fix it", []),
                ("assistant", Contentless(), [("bash", Unparsed("{"))]),
            ],
            "coding",
            "example",
        ),
    }


@pytest.mark.parametrize("own", ADMITTED_FORMS.values(), ids=ADMITTED_FORMS)
def test_the_run_takes_its_own_problems_in_every_form_the_field_admits_with_the_check_s_after_them(
    own: object,
) -> None:
    """Pydantic admits a tuple, a list, a set, an iterator, a generator or a sequence by index for the problems field, and the check's problems ride along in every form on the validated messages.

    Each name once after the typed tuple; no validator reads the raw field.
    """

    run = run_named("example", 3, **checked_fields(), problems=own)

    assert run.problems == ("own", MESSAGE_WITHOUT_CONTENT, ARGUMENTS_MALFORMED)
    assert run.messages == list(checked_fields()["messages"])


@pytest.mark.parametrize(("own", "kind"), REFUSED_FORMS.values(), ids=REFUSED_FORMS)
def test_a_problems_value_outside_the_field_is_the_field_s_own_refusal_by_place_and_kind(
    own: object, kind: str
) -> None:
    """A mapping, a bytearray, a text or a null is no tuple and an entry that is no text is no name: each is pydantic's refusal through run_named, by the place and the kind, never a value and never a TypeError from a validator reading the raw field."""

    with pytest.raises(
        RowShapeError, match=f"^example: row 3: {re.escape(kind)}"
    ) as refused:
        run_named("example", 3, **checked_fields(), problems=own)

    assert PLANTED not in str(refused.value)
    assert "example-marker" not in str(refused.value)


def test_the_check_s_words_and_every_run_s_messages_come_from_the_check_alone() -> None:
    """A reader added tomorrow gets the check's problems from the check, never from its own code, and an adapter that builds its messages around the check, a list rebuilt from the check's result among them, loses them: both are red here.

    No module of the sources package but the check's own names MESSAGE_WITHOUT_CONTENT or
    ARGUMENTS_MALFORMED, and every Run or run_named call in the package takes its messages from
    the check, turns_of or mapping_turns, bare or as records' attribute, inline or through a name
    bound to it alone; a format reader's own turns_of hands turns, not messages, and is no entry.
    A planted module of each kind reads red through the same two readers, so a green census is
    one that can fail.
    """

    modules = sorted(SOURCES_FOLDER.rglob("*.py"))
    assert len(modules) > 20

    naming = {
        str(module.relative_to(SOURCES_FOLDER)): words
        for module in modules
        if module != CHECK_MODULE
        for words in (check_words_named(ast.parse(module.read_bytes())),)
        if words
    }
    around = {
        str(module.relative_to(SOURCES_FOLDER)): lines
        for module in modules
        for lines in (runs_built_around_the_check(ast.parse(module.read_bytes())),)
        if lines
    }
    assert (naming, around) == ({}, {})

    planted = ast.parse(
        "from .records import MESSAGE_WITHOUT_CONTENT\n"
        "def run_of(row):\n"
        "    messages = turns_of(turns, PILLAR, NAME)\n"
        "    messages = [*messages, closing]\n"
        "    a = Run(messages=messages, problems=(records.ARGUMENTS_MALFORMED,))\n"
        "    b = run_named(NAME, None, messages=[])\n"
        "    c = Run(messages=turns_of(turns, PILLAR, NAME))\n"
        "    d = Run(messages=records.turns_of(turns, PILLAR, NAME))\n"
        "    e = run_named(NAME, None, messages=mapping_turns(entries, PILLAR, NAME))\n"
        "    f = Run(messages=atif.turns_of(steps, NAME, where))\n"
    )
    assert check_words_named(planted) == [
        "ARGUMENTS_MALFORMED",
        "MESSAGE_WITHOUT_CONTENT",
    ]
    assert runs_built_around_the_check(planted) == [5, 6, 10]


def test_every_location_of_every_source_is_pinned_to_one_hub_commit() -> None:
    """A location on a moving ref returns silently without this pin: every hf:// location of every registry source carries a forty-hex commit, one commit per source, so a run resolves nothing and funnel.json names the upstream exactly."""

    for name, source in SOURCES.items():
        locations = [entry.path for entry in source.entries]
        revisions = {hub.located(location).revision for location in locations}
        assert len(revisions) == 1, name
        (revision,) = revisions
        assert revision is not None and hub.COMMIT.fullmatch(revision), name
        assert hub.revision_of(locations) == HubCommit(commit=revision), name

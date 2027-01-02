"""The harness cells: the family picks the harness, the placement's file goes where the harness reads it, the cut trajectory becomes ATIF, the answer meets the four checks, and the stage asks once per cell and model.

The worker here is the stand-in under tests/helpers/workers, which answers from the request
itself; the real worker's run on verbatim's example harness is the gateway's
tests/harness.test.ts.
"""

import json
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import yaml
from helpers.endpoint import ENDPOINT, grouped
from helpers.replay import (
    FIRST,
    MODEL,
    OTHER_MODEL,
    RULES_SHORT,
    SELECTED,
    SESSION_A,
    SOURCE,
    options,
    run_tier,
)
from pydantic import TypeAdapter

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.atif import Record, StepRecord, TrajectoryRecord
from thirdviewbench.contracts.harness import (
    SERVED,
    AbsentPath,
    HarnessContext,
    HarnessId,
    PlacementFile,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.run import (
    HARNESS_PLACEMENTS,
    BaselinePosition,
    Cell,
    CellForm,
    Context,
    HarnessCell,
    PlainCell,
    RulePosition,
    SentSystem,
    SentUser,
)
from thirdviewbench.contracts.sessions import TokenizerName
from thirdviewbench.contracts.survey.run import (
    Message,
    MessageRole,
    ToolCall,
    TruncatedText,
    TurnKind,
)
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.survey.outputs.atif_store import (
    document_records,
    trajectory_body,
)
from thirdviewbench.data.survey.sources.records import (
    GAP_MARKER,
    NATIVE_GAPS,
    NO_NATIVE_GAP,
    native_text,
    rendered_text,
)
from thirdviewbench.run.replay import harness as harness_module
from thirdviewbench.run.replay.calls import wire_of
from thirdviewbench.run.replay.contexts import (
    Body,
    RenderedTurn,
    TokenMeasure,
    context_hash,
    measure_of,
    recut,
    rendered,
    wire_text,
)
from thirdviewbench.run.replay.harness import (
    EPOCH,
    HISTORY,
    READS,
    UNLAID,
    USER_FORM_REFUSED,
    HarnessAsk,
    atif_text,
    checked,
    derived,
    document_of,
    form_refusal,
    harness_context,
    harness_messages,
    harness_of,
    harness_tools,
    haystack_steps,
    message_of,
    placement_files,
    query_of,
    request_of,
    skill_text,
    steps_of,
    unlaid,
    written_turns,
)
from thirdviewbench.run.replay.run import Assembly, planned, under_model
from thirdviewbench.run.replay.store import generation_key, mode_of
from thirdviewbench.run.replay.tier import read_tier
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import GATEWAY, PACKAGE, GroupedModel

# The hand-written documents: the expected ATIF of session A's eight turns, and the worker's example contexts the gateway's tests own.
EXPECTED_ATIF = PACKAGE / "tests" / "data" / "harness" / "trajectory.atif.jsonl"
CONTEXTS = GATEWAY / "tests" / "data" / "harness" / "contexts.jsonl"

# The stand-in worker, which answers from the request and stages the failures its markers name.
STAND_IN = PACKAGE / "tests" / "helpers" / "workers" / "harness.mts"

# The turn's text, the query of every ask here.
QUERY = "Now the tests folder."

# Every line of a trajectories document, read under the ATIF contract.
RECORD = TypeAdapter(Record)

# A model under each family, and one under none, as a run names them.
FAMILIES = [
    ("claude-opus-5", "claude-code"),
    ("anthropic/claude-sonnet-5-6", "claude-code"),
    ("gpt-6.3-astra", "codex"),
    ("openai/gpt-6.3-astra", "codex"),
    ("gemini-4-neon", "antigravity"),
    ("Claude-Mythos-5", "claude-code"),
    ("qwen-3", "opencode"),
    ("stand-in-model", "opencode"),
]


def example_contexts() -> list[HarnessContext]:
    """The worker's hand-written example answers: the example harness's, then a claude-code one with every part kind."""

    return [
        HarnessContext.model_validate_json(line)
        for line in CONTEXTS.read_text(encoding="utf-8").splitlines()
    ]


def served(answer: HarnessContext) -> HarnessContext:
    """The answer as a harness a run serves, claude-code, gave it: a cell refuses verbatim's example harness."""

    return answer.model_copy(
        update={
            "harness": HarnessId(name="claude-code", version=answer.harness.version)
        }
    )


def session_turns(root: Path) -> tuple[TokenMeasure, list[RenderedTurn]]:
    """Session A's eight turns as the contexts stage renders them over the tier at `root`, with the tier's measure."""

    tier = read_tier(root)
    measure = measure_of(tier.declared.tokenizer)
    turns = rendered(stripped_messages(tier.messages(SESSION_A)), measure, FIRST)

    return measure, turns


def ask_of(
    root: Path,
    turns: list[RenderedTurn],
    *,
    rule: str = RULES_SHORT,
    query: str = QUERY,
    model: GroupedModel = MODEL,
) -> HarnessAsk:
    """A project-file ask over the first trajectory at distance 0, its body the turns whole."""

    tier = read_tier(root)
    pointer = tier.pointers[FIRST]
    body = Body(0, list(turns), [], 0, 0, False, [])
    position: RulePosition | BaselinePosition
    if rule:
        position = RulePosition(
            kind="rule",
            session_sha256=FIRST,
            query=1,
            placement="project_file",
            distance=0,
            direction="against",
            form="short",
        )
    else:
        position = BaselinePosition(
            kind="baseline", session_sha256=FIRST, query=1, family="harness", distance=0
        )

    return HarnessAsk(
        position,
        model,
        harness_of(model.id),
        body,
        query,
        rule,
        "project_file" if rule else None,
        pointer,
        "example-model",
    )


def message(role: MessageRole, kind: TurnKind, text: str, *calls: ToolCall) -> Message:
    """One recorded message of a session, as the survey's contract holds it."""

    return Message(
        role=role, kind=kind, provenance="recorded", text=text, tool_calls=list(calls)
    )


def turns_of(messages: list[Message]) -> list[RenderedTurn]:
    """The messages as the contexts stage renders them, every result paired with its call where the turns are rendered."""

    return rendered(stripped_messages(messages), measure_of("o200k_base"), "t-0009")


def harness_cell(context: Context) -> HarnessCell:
    """The harness cell of a context the worker derived, the one kind the harness placements make."""

    assert context.cell.kind == "harness"

    return context.cell


@pytest.mark.parametrize(("model", "harness"), FAMILIES)
def test_the_harness_follows_the_models_family(model: str, harness: str) -> None:
    """The owner's rule: claude under Claude Code, gpt under Codex, gemini under Antigravity, every other family under OpenCode, the provider prefix and the case aside."""

    assert harness_of(model) == harness


def test_a_placement_no_harness_lays_is_refused_by_name_before_the_tier_is_read(
    tmp_path: Path,
) -> None:
    """The memory placements follow a project slug verbatim settles, and a harness without a known skills or hook file lays none: the plan refuses the pair by placement, harness and model as given, and reads nothing."""

    words = unlaid(["project_file", "memory_index"], [MODEL])

    assert words == (
        "--placement memory_index: opencode, the harness of model example:stand-in-model: "
        "the harness reads its memory under a project slug of the workspace, which verbatim "
        "settles and this run does not lay"
    )
    assert unlaid(["project_file", "skill", "every_turn_hook"], [MODEL]) == (
        "--placement skill: opencode, the harness of model example:stand-in-model: "
        "no skills folder of the harness is known to this run"
    )
    assert unlaid(["project_file", "system"], [MODEL]) is None
    assert form_refusal(["system", "project_file"], "user") == USER_FORM_REFUSED
    assert form_refusal(["system"], "user") is None
    assert form_refusal(["project_file"], "tool") is None
    with pytest.raises(RunError, match=r"^--tool-turns user: a harness placement"):
        planned(
            options(
                tmp_path / "user",
                ENDPOINT,
                placements=("project_file",),
                distances=(0,),
                tool_turns="user",
            )
        )

    out = tmp_path / "out"
    given = options(out, ENDPOINT, placements=("memory_index",), distances=(0,))
    missing = GivenFolder(Given("missing"), tmp_path / "missing")
    with pytest.raises(RunError, match=r"^--placement memory_index: opencode"):
        planned(replace(given, tier=missing))


def test_the_placement_files_put_the_rule_where_each_harness_reads_it(
    tmp_path: Path,
) -> None:
    """The project file at the workspace root under each harness's name, the skill under the harness's skills folder, Claude Code's hook as a command printing the rule, and nothing for a baseline.

    The skill's description is the rule's first line and its body the rule whole. A pair this run
    lays no file for, and a placement with no branch of its own, are refused through the one form,
    by the ask's place, placement and model.
    """

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    rule = "one item per line\nno prose around it"
    ask = replace(ask_of(root, turns, rule=rule), harness="claude-code")

    assert [
        placement_files(replace(ask, harness=harness))
        for harness in ("claude-code", "codex", "opencode", "antigravity")
    ] == [
        [PlacementFile(home="workspace", path=name, content=f"{rule}\n")]
        for name in ("CLAUDE.md", "AGENTS.md", "AGENTS.md", "AGENTS.md")
    ]
    skill = placement_files(replace(ask, placement="skill"))
    assert [(file.home, file.path) for file in skill] == [
        ("workspace", ".claude/skills/reader-rule/SKILL.md")
    ]
    assert skill[0].content == (
        f"---\nname: reader-rule\ndescription: one item per line\n---\n\n{rule}\n"
    )
    assert placement_files(replace(ask, harness="antigravity", placement="skill"))[
        0
    ].path == (".agents/skills/reader-rule/SKILL.md")
    hook = placement_files(
        replace(ask, placement="every_turn_hook", rule="it's a rule")
    )
    assert [(file.home, file.path) for file in hook] == [
        ("workspace", ".claude/settings.json")
    ]
    settings = json.loads(hook[0].content)
    assert settings["hooks"]["UserPromptSubmit"][0]["hooks"] == [
        {"type": "command", "command": "printf '%s' 'it'\"'\"'s a rule'"}
    ]
    assert placement_files(replace(ask, harness="codex", rule="")) == []
    assert placement_files(replace(ask, placement=None, rule="")) == []
    not_laid = r" under model example:stand-in-model: no file of this run lays the placement for the harness$"
    with pytest.raises(RunError, match=rf"^[^:]+: skill{not_laid}"):
        placement_files(replace(ask, harness="codex", placement="skill"))
    with pytest.raises(RunError, match=rf"^[^:]+: system{not_laid}"):
        placement_files(replace(ask, placement="system"))


def test_the_cut_trajectory_is_written_as_atif_with_counted_metrics_and_no_bench_slot(
    tmp_path: Path,
) -> None:
    """Session A's turns through the store's one writer are the hand-checked document's bytes, every line under the ATIF contract.

    One step per turn with a result folded into its call's step; every agent step's input tokens
    are the counts before it and its output tokens its own; the trajectory and its first step start
    at the epoch; no status, no environments, no action type and no bench slot.
    """

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    ask = ask_of(root, turns)
    kept = written_turns(turns)

    document = document_of(ask, kept)
    text = atif_text(document)

    assert text == EXPECTED_ATIF.read_text(encoding="utf-8")
    records = [RECORD.validate_python(json.loads(line)) for line in text.splitlines()]
    trajectory = records[1]
    assert isinstance(trajectory, TrajectoryRecord)
    assert trajectory.trajectory_id == FIRST
    body = trajectory.trajectory
    assert body.agent.model is not None
    assert (body.agent.name, body.agent.model.name) == (SOURCE, "example-model")
    assert (body.status, body.environments, body.extensions) == (None, None, None)
    assert body.start_time == EPOCH
    steps = [record.step for record in records[2:] if isinstance(record, StepRecord)]
    assert len(steps) == len([turn for turn in kept if turn.role != "tool"]) == 6
    assert steps[0].start_time == EPOCH
    for step in steps:
        assert step.extensions is None
        for action in step.actions or []:
            assert (action.type, action.executor, action.extensions) == (
                None,
                None,
                None,
            )
    agent_steps = [step for step in steps if step.source == "agent"]
    counted = [
        (sum(before.tokens for before in kept[:index]), turn.tokens)
        for index, turn in enumerate(kept)
        if turn.role == "assistant"
    ]
    assert [
        (step.metrics.input_tokens, step.metrics.output_tokens)
        for step in agent_steps
        if step.metrics is not None
    ] == counted
    assert all(step.metrics is None for step in steps if step.source != "agent")


def test_a_trajectory_carries_the_recorded_model_alone_whatever_the_model_string_names(
    tmp_path: Path,
) -> None:
    """The trajectory's agent model is the recorded model and nothing else: a provider before the slash of the model under test rides in the model string alone, where verbatim reads it since build 925, for OpenCode as for every harness.

    Build 872 needed the provider on OpenCode's trajectory too; the driver's copy of it went with the bump.
    """

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    kept = written_turns(turns)

    def agent_model(model: str) -> object:
        ask = ask_of(root, turns, model=GroupedModel(MODEL.endpoint, model))
        trajectory = document_of(ask, kept)[1]
        body = trajectory["trajectory"]
        assert isinstance(body, dict)
        agent = body["agent"]
        assert isinstance(agent, dict)
        return agent["model"]

    assert agent_model("openrouter/qwen-3") == {"name": "example-model"}
    assert agent_model("qwen-3") == {"name": "example-model"}
    assert agent_model("anthropic/claude-opus-5") == {"name": "example-model"}
    assert harness_of("anthropic/claude-opus-5") == "claude-code"


def test_a_result_with_no_open_call_is_left_out_of_the_harness_trajectory() -> None:
    """A result whose call is open on no assistant turn before it has no harness session to sit in, whatever its row's role; the rest stay in order and the haystack's steps follow the written turns.

    The results left out: a leading one, a second one for the one call, one after a turn with no
    call.
    """

    turns = turns_of(
        [
            message("tool", "tool_result", "a result of a cut call"),
            message(
                "user", "tool_result", "a result under the user role, its call cut"
            ),
            message("user", "human", "List the files."),
            message(
                "assistant",
                "assistant",
                "",
                ToolCall(name="ls", arguments={"path": "."}),
            ),
            message("tool", "tool_result", "README.md"),
            message("user", "tool_result", "a second result for one call"),
            message("assistant", "assistant", "README.md"),
            message("tool", "tool_result", "a result after a turn with no call"),
        ]
    )

    assert [t.text for t in written_turns(turns)] == [
        "List the files.",
        "",
        "README.md",
        "README.md",
    ]
    # The first three turns stacked: of them only the human turn at index 2 is written, step 1; four stacked adds
    # the assistant turn, step 2; six adds results alone, which fold into step 2; none stacked, no step.
    assert haystack_steps(Body(0, turns, [], 0, 3, False, [])) == {1}
    assert haystack_steps(Body(0, turns, [], 0, 4, False, [])) == {1, 2}
    assert haystack_steps(Body(0, turns, [], 0, 6, False, [])) == {1, 2}
    assert haystack_steps(Body(0, turns, [], 0, 0, False, [])) == set()


@pytest.mark.parametrize("tokenizer", ["words", "o200k_base"])
@pytest.mark.parametrize(
    ("first_role", "second_role"),
    [("tool", "tool"), ("user", "user"), ("user", "tool")],
)
def test_a_cut_at_every_distance_keeps_each_surviving_call_its_own_result_under_either_counter(
    tokenizer: TokenizerName, first_role: MessageRole, second_role: MessageRole
) -> None:
    """Two calls on one assistant turn, answered under either result role: at every cut under the words counter and under a tiktoken one, the surviving calls are a run of whole calls at the end, each with its own result by id, never one dropped or astray.

    The cut turn counts exactly what was asked; its calls are the longest fitting run of whole
    calls at the end, counted here independently of the cut, never read off the shape of the cut
    text, which the words counter re-joins with spaces; a partly cut call rides as text with no
    result; a turn cut to no words and no call, keep 0 among them, is no message. Each pair is
    read back by id from the written turns and as the writer's action outputs. The words counter
    lands every cut; a tiktoken cut that lands on no count is refused by the trajectory's place,
    never a drop.
    """

    measure = measure_of(tokenizer)
    turns = rendered(
        stripped_messages(
            [
                message("user", "human", "Read both files."),
                message(
                    "assistant",
                    "assistant",
                    "Reading both.",
                    ToolCall(name="Read", arguments={"path": "the first file"}),
                    ToolCall(name="Read", arguments={"path": "the second file"}),
                ),
                message(first_role, "tool_result", "FIRST"),
                message(second_role, "tool_result", "SECOND"),
                message("user", "human", "And now?"),
            ]
        ),
        measure,
        "t-0009",
    )
    assistant = turns[1]
    lines = [call.text for call in assistant.calls]
    texts = {"the first file": "FIRST", "the second file": "SECOND"}
    seen: set[int] = set()

    for keep in range(assistant.tokens):
        # The calls that must survive, counted here and not read off the cut: the longest run of whole calls at the
        # end whose lines fit in the budget.
        expected = max(
            count
            for count in range(len(lines) + 1)
            if measure.count(["\n".join(lines[len(lines) - count :])])[0] <= keep
        )
        try:
            cut = recut("trajectory 1 of 1", turn=assistant, keep=keep, measure=measure)
        except RunError as refused:
            assert tokenizer != "words"
            assert str(refused).startswith(
                "trajectory 1 of 1: no cut of a message lands on "
            )
            continue

        assert measure.count([wire_text(cut)])[0] == keep
        assert cut.tokens == keep
        assert cut.calls == assistant.calls[len(assistant.calls) - expected :]
        paths = [str(call.arguments["path"]) for call in assistant.calls][
            len(assistant.calls) - expected :
        ]
        seen.add(len(paths))
        kept = written_turns([turns[0], cut, *turns[2:]])
        assert [t.kind for t in kept] == [
            "human",
            *(["assistant"] if cut.text or cut.calls else []),
            *(["tool_result"] * len(paths)),
            "human",
        ]
        results = [t for t in kept if t.kind == "tool_result"]
        assert [t.call_id for t in results] == [call.id for call in cut.calls]
        assert [t.text for t in results] == [texts[path] for path in paths]
        records = document_records(
            [message_of(t, t.text) for t in kept],
            trajectory_id="t",
            body=trajectory_body(SOURCE, "example-model"),
        )
        outputs = [
            (action.arguments["path"], [part.text for part in action.output or []])
            for record in records
            if isinstance(record, StepRecord)
            for action in record.step.actions or []
        ]
        assert outputs == [(path, [texts[path]]) for path in paths]

    # The enumeration met the three shapes: no call, the second alone, both.
    assert seen == {0, 1, 2}


@pytest.mark.parametrize("line", ["# one item per line", "rule: one item per line"])
def test_the_skill_frontmatter_reads_back_the_rules_first_line_whatever_it_holds(
    line: str,
) -> None:
    """The skill's description is the rule's first line through PyYAML, never quoted by hand: a heading marker and a colon-space, which an unquoted scalar loses or breaks on, read back as the line, and the body is the rule whole."""

    text = skill_text(f"{line}\nno prose around it")
    opening, front, body = text.split("---\n")

    assert opening == ""
    assert yaml.safe_load(front) == {"name": "reader-rule", "description": line}
    assert body == f"\n{line}\nno prose around it\n"


def test_a_cell_of_a_kind_outside_the_union_is_refused_by_every_consumer() -> None:
    """Every consumer of a context's cell narrows the union by a match that ends in assert_never, so a kind the contract does not know fails loudly at each instead of falling to a default."""

    planted = cast("Context", SimpleNamespace(cell=SimpleNamespace(kind="other")))
    consumers: list[Callable[[], object]] = [
        lambda: mode_of(planted),
        lambda: under_model(planted, MODEL),
        lambda: wire_of(planted),
        lambda: query_of(planted.cell),
    ]

    for consumer in consumers:
        with pytest.raises(AssertionError):
            consumer()


def test_the_worker_request_names_the_file_the_harness_the_model_the_turn_and_the_files(
    tmp_path: Path,
) -> None:
    """The request carries the ATIF path as given, the harness of the model's family, the model string as the group knows it, the turn, the continuous history, the placement's files, and the read paths it lays nothing at."""

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    path = tmp_path / "1.atif.jsonl"

    request = request_of(ask_of(root, turns), path)
    baseline = request_of(ask_of(root, turns, rule=""), path)
    union = {(read.home, read.path) for reads in READS.values() for read in reads}

    assert request.model_dump() == {
        "atif": str(path),
        "harness": "opencode",
        "model": "stand-in-model",
        "turn": QUERY,
        "history": HISTORY,
        "files": [
            {"home": "workspace", "path": "AGENTS.md", "content": f"{RULES_SHORT}\n"}
        ],
        "absent": [
            {"home": home, "path": read}
            for home, read in sorted(union - {("workspace", "AGENTS.md")})
        ],
    }
    assert baseline.files == []
    assert baseline.absent == [
        AbsentPath(home=home, path=read) for home, read in sorted(union)
    ]
    assert HISTORY == "continuous"


def test_a_request_names_every_path_any_harness_reads_that_it_lays_nothing_at(
    tmp_path: Path,
) -> None:
    """One table, READS, drives the lay and the absent list: a request's absent paths are every path any served harness reads under the workspace or the user home, less what the request lays, so a leftover of one harness feeds no other's context.

    A Claude Code baseline names Antigravity's, Codex's and OpenCode's AGENTS.md beside its own
    CLAUDE.md, and Claude Code's own fallback AGENTS.md; a skill ask on Claude Code names every
    path but its skill file; every harness placement is either laid at a READS path or named in
    UNLAID, never both and never neither, so a new kind enters both by construction.
    """

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    rule = ask_of(root, turns)
    baseline = ask_of(root, turns, rule="")
    union = {(read.home, read.path) for reads in READS.values() for read in reads}

    claude_baseline = request_of(
        replace(baseline, harness="claude-code"), tmp_path / "1.atif.jsonl"
    )
    assert claude_baseline.files == []
    assert {(p.home, p.path) for p in claude_baseline.absent} == union
    assert {("workspace", "AGENTS.md"), ("workspace", "CLAUDE.md")} <= union
    assert ("workspace", ".agents/skills/reader-rule/SKILL.md") in union
    assert ("user", ".config/opencode/AGENTS.md") in union
    skill = request_of(
        replace(rule, harness="claude-code", placement="skill"),
        tmp_path / "2.atif.jsonl",
    )
    assert [(f.home, f.path) for f in skill.files] == [
        ("workspace", ".claude/skills/reader-rule/SKILL.md")
    ]
    assert {(p.home, p.path) for p in skill.absent} == union - {
        ("workspace", ".claude/skills/reader-rule/SKILL.md")
    }
    for harness in SERVED:
        for placement in HARNESS_PLACEMENTS:
            laid_at = [read for read in READS[harness] if read.placement == placement]
            assert (len(laid_at) == 1) != ((placement, harness) in UNLAID), (
                harness,
                placement,
            )


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ("step", "step 4 of 4 is in no message of the request"),
        ("rule", "the rule is in no text of the request"),
        ("home", "a text of the request names this machine's home"),
        ("exact", "the profile is not exact under the continuous history"),
    ],
)
def test_each_check_refuses_by_the_ask_and_the_check(
    tmp_path: Path, change: str, words: str
) -> None:
    """The four checks over the example answer, each refused by the trajectory's place, the placement, the model as given and the check, the untouched answer passing.

    The last step left out of every origin; the rule gone from every text; this machine's home in
    a text; the profile inexact.
    """

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    ask = ask_of(root, turns, rule="one item per line, no prose")
    answer = example_contexts()[0]
    checked(ask, answer, 4)

    document = answer.model_dump(mode="json")
    if change == "step":
        document["messages"][4]["origin"] = {"from": "injected", "kind": "reminder"}
    if change == "rule":
        document["system"][0]["text"] = "You are the example harness."
    if change == "home":
        document["system"][0]["text"] += f"\nWorking directory: {Path.home()}/work"
    if change == "exact":
        document["profile"]["exact"] = False
    changed = HarnessContext.model_validate(document)

    with pytest.raises(RunError) as refused:
        checked(ask, changed, 4)

    assert str(refused.value) == (
        f"trajectory 1 of 2: project_file under model example:stand-in-model: {words}"
    )


def test_the_harness_context_counts_tokens_the_distance_and_the_haystacks_share(
    tmp_path: Path,
) -> None:
    """Over the example answer under the words measure: the tokens, the distance, the haystack's share and the hash, each by its rule.

    The tokens are the system prompt's and every message's texts counted; the distance runs from
    the rule's message, or the start where the rule sits in the system prompt, to the message
    before the turn; the haystack's share is the messages whose steps the body stacked; the hash
    covers the cell and the form.
    """

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    measure = measure_of("words")
    answer = served(example_contexts()[0])
    ask = ask_of(root, turns, rule="one item per line, no prose")
    stacked = HarnessAsk(
        ask.position,
        ask.model,
        ask.harness,
        Body(50, list(turns), ["example-agent/" + "a" * 64], 20, 2, False, []),
        ask.query,
        ask.rule,
        ask.placement,
        ask.pointer,
        ask.recorded_model,
    )

    context = harness_context(ask, answer, measure, "tool")
    shared = harness_context(stacked, answer, measure, "tool")

    system = measure.count([answer.system[0].text])[0]
    texts = [
        "List the files in the project root. One name per line, no prose around them.",
        'ls({"path": "."})',
        "README.md\npyproject.toml\nsrc\ntests",
        "README.md\npyproject.toml\nsrc\ntests",
        "Now the src folder, the same shape.",
        QUERY,
    ]
    counts = measure.count(texts)
    assert context.cell.kind == "harness"
    assert (harness_cell(context).model, harness_cell(context).harness) == (
        str(MODEL),
        answer,
    )
    assert context.tokens == system + sum(counts)
    assert context.measured == sum(counts[:-1])
    assert (context.haystack_tokens, context.haystack, context.trimmed) == (
        0,
        [],
        False,
    )
    assert context.rule_hash is not None
    assert context.hash == context_hash(context.cell, form="tool")
    assert context.hash != context_hash(context.cell, form="user")
    assert shared.haystack_tokens == sum(counts[:3])
    assert shared.haystack == stacked.body.haystack

    baseline = harness_context(ask_of(root, turns, rule=""), answer, measure, "tool")
    assert (baseline.rule_hash, baseline.measured) == (None, sum(counts[:-1]))


def test_the_query_of_a_cell_is_its_last_message_or_the_turns_own_text() -> None:
    """A plain cell's query is its last message's content; a harness cell's the turn's text parts of its last message, an injected part among them left out."""

    plain = PlainCell(
        kind="plain",
        messages=[
            SentSystem(role="system", content="rule"),
            SentUser(role="user", content="the query"),
        ],
    )
    example, claude = example_contexts()
    document = claude.model_dump(mode="json")
    document["messages"][-1]["parts"].insert(
        0,
        {
            "type": "text",
            "text": "a reminder",
            "origin": {"from": "injected", "kind": "reminder"},
        },
    )
    reminded = HarnessContext.model_validate(document)

    assert query_of(plain) == "the query"
    assert query_of(example_cell(served(example))) == QUERY
    assert query_of(example_cell(reminded)) == "Now rename it."


def example_cell(answer: HarnessContext) -> CellForm:
    """A harness cell over the answer under the tests' model."""

    return HarnessCell(kind="harness", model=str(MODEL), harness=answer)


def test_the_mode_of_a_context_is_replay_or_its_harness() -> None:
    """A plain context generates under replay, a harness context under its harness, the word every generation's key covers."""

    plain = Context(
        hash="0" * 64,
        tool_turns="tool",
        cell=PlainCell(kind="plain", messages=[SentUser(role="user", content="q")]),
        tokens=1,
        measured=0,
        haystack_tokens=0,
        haystack=[],
        trimmed=False,
        rule_hash=None,
    )
    harness = plain.model_copy(update={"cell": example_cell(example_contexts()[1])})

    assert mode_of(plain) == "replay"
    assert mode_of(harness) == "claude-code"


def test_the_harness_request_goes_out_as_the_chat_apis_messages_and_tools() -> None:
    """Over the claude-code example, every part kind goes out in the chat API's one form for it, or not at all.

    The system blocks join as one system message; an injected project-file part is the user's
    text; a reasoning part and an opaque part are left out; a call's text arguments go as given; a
    result is a tool message answering its call; an image is an image part; a provider-hosted tool
    is left out and a function tool declared with its description and parameters.
    """

    claude = example_contexts()[1]

    messages = harness_messages(claude)
    tools = harness_tools(claude)

    assert messages == [
        {
            "role": "system",
            "content": "You are a coding agent.\n\nThe workspace is a repository.",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "one item per line, no prose"},
                {"type": "text", "text": "Rename the config loader."},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": '{"file_path": "src/config.ts"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "export function loadConfig() {}",
            "tool_call_id": "toolu_1",
        },
        {"role": "user", "content": [{"type": "text", "text": "Now rename it."}]},
    ]
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Reads a file.",
                "parameters": {"type": "object"},
            },
        }
    ]
    example = example_contexts()[0]
    assert harness_messages(example)[3] == {
        "role": "tool",
        "content": "README.md\npyproject.toml\nsrc\ntests",
        "tool_call_id": "2-1",
    }
    posted = json.loads(json.dumps(harness_messages(example)))
    assert posted[2]["tool_calls"][0]["function"]["arguments"] == '{"path": "."}'


def test_an_image_in_a_user_message_rides_as_an_image_part() -> None:
    """An image part of a user message goes out as the chat API's image content part, inline bytes as a data URL and a URL as given."""

    claude = example_contexts()[1]
    document = claude.model_dump(mode="json")
    document["messages"][-1]["parts"] = [
        {"type": "text", "text": "see"},
        {
            "type": "image",
            "source": {"kind": "url", "url": "https://example.com/a.png"},
        },
        {
            "type": "image",
            "source": {"kind": "base64", "media_type": "image/png", "data": "AAAA"},
        },
    ]

    messages = harness_messages(HarnessContext.model_validate(document))

    assert messages[-1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "see"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }


@pytest.fixture
def scratch_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The OS temp dir under tmp_path for the test, so the folder the driver writes its ATIF files into is read back by its absence."""

    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    monkeypatch.setattr(tempfile, "tempdir", None)


def test_derived_answers_through_the_worker_and_removes_its_files(
    tmp_path: Path, scratch_temp: Path
) -> None:
    """The stand-in answers each ask in order, a rule cell and a baseline, each answer checked and made a context under its model; the folder the ATIF files were written into is gone after."""

    root = run_tier(tmp_path)
    measure, turns = session_turns(root)
    asks = [ask_of(root, turns), ask_of(root, turns, rule="")]
    rate = options(tmp_path / "out", ENDPOINT).rate

    contexts = derived(asks, measure, rate, "tool", script=STAND_IN)

    assert [context.cell.kind for context in contexts] == ["harness", "harness"]
    assert [context.rule_hash is not None for context in contexts] == [True, False]
    assert RULES_SHORT in harness_cell(contexts[0]).harness.system[0].text
    assert RULES_SHORT not in harness_cell(contexts[1]).harness.system[0].text
    assert contexts[0].hash != contexts[1].hash
    assert list(scratch_temp.iterdir()) == []


def test_a_refusal_ends_the_plan_on_the_ask_by_its_kind_and_the_workers_exit_code(
    tmp_path: Path, scratch_temp: Path
) -> None:
    """A worker refusal is final: the plan ends on the refused ask by its place, placement and model, the refusal's kind and the worker's exit code, never the worker's words, after the asks before it were answered; the files are gone after."""

    root = run_tier(tmp_path)
    measure, turns = session_turns(root)
    asks = [ask_of(root, turns), ask_of(root, turns, query=f"{QUERY} [refuse]")]
    rate = options(tmp_path / "out", ENDPOINT).rate

    with pytest.raises(RunError) as refused:
        derived(asks, measure, rate, "tool", script=STAND_IN)

    assert str(refused.value) == (
        "trajectory 1 of 2: project_file under model example:stand-in-model: the harness "
        "worker refused the cell, exit 1"
    )
    assert list(scratch_temp.iterdir()) == []


def test_a_worker_failure_past_the_last_cell_is_refused_in_its_own_form_with_no_ask(
    tmp_path: Path, scratch_temp: Path
) -> None:
    """A worker that answers every cell and then fails with a line naming no request has no ask behind it: the plan ends in the failure's own form, the fixed kind and the exit code, never an index past the asks."""

    root = run_tier(tmp_path)
    measure, turns = session_turns(root)
    asks = [ask_of(root, turns, query=f"{QUERY} [fail after]")]
    rate = options(tmp_path / "out", ENDPOINT).rate

    with pytest.raises(RunError) as refused:
        derived(asks, measure, rate, "tool", script=STAND_IN)

    assert str(refused.value) == "the harness worker failed past the last cell, exit 1"
    assert list(scratch_temp.iterdir()) == []


def test_a_death_is_run_again_under_the_policy_waits_and_refused_past_them(
    tmp_path: Path, scratch_temp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that dies is run again from the first unanswered ask after the policy's wait, up to its retries, then the plan ends on that ask naming the death; the waits are the policy's schedule."""

    root = run_tier(tmp_path)
    measure, turns = session_turns(root)
    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    rate = options(tmp_path / "out", ENDPOINT).rate
    waits: list[float] = []

    once = [ask_of(root, turns), ask_of(root, turns, query=f"{QUERY} [die x1]")]
    contexts = derived(once, measure, rate, "tool", script=STAND_IN, sleep=waits.append)

    assert len(contexts) == 2
    assert len(waits) == 1
    assert 0 <= waits[0] <= rate.backoff_seconds

    always = [ask_of(root, turns, query=f"{QUERY} [die]")]
    with pytest.raises(RunError) as refused:
        derived(always, measure, rate, "tool", script=STAND_IN, sleep=waits.append)

    assert str(refused.value) == (
        "trajectory 1 of 2: project_file under model example:stand-in-model: the harness "
        "worker left no answer past the retries, exit 3"
    )
    assert len(waits) == 1 + rate.retries
    assert list(scratch_temp.iterdir()) == []


def test_the_contexts_stage_derives_one_context_per_cell_and_model_with_its_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project-file placement over two models: per query one rule context and one baseline per model, each cell line naming its own model's contexts, and the plain placements beside them untouched.

    A harness context counts under its own model alone and generates under the harness's mode.
    """

    monkeypatch.setattr(harness_module, "HARNESS_SCRIPT", STAND_IN)
    out = tmp_path / "out"
    given = options(
        out,
        ENDPOINT,
        models=(MODEL, OTHER_MODEL),
        placements=("system", "project_file"),
        distances=(0,),
    )

    work = planned(given)

    queries = work.plan.queries
    harness_cells = [
        cell for cell in work.cells if cell.position.placement == "project_file"
    ]
    plain_cells = [cell for cell in work.cells if cell.position.placement == "system"]
    assert (len(plain_cells), len(harness_cells)) == (queries, 2 * queries)
    contexts = work.contexts
    for cell in harness_cells:
        context, baseline = contexts[cell.context], contexts[cell.baseline]
        assert (context.cell.kind, baseline.cell.kind) == ("harness", "harness")
        assert harness_cell(context).model == harness_cell(baseline).model
        assert (context.rule_hash is not None, baseline.rule_hash) == (True, None)
        assert RULES_SHORT in harness_cell(context).harness.system[0].text
        assert harness_cell(context).harness.harness.name == "opencode"
        assert query_of(context.cell) == SELECTED_QUERY_OF[cell.position.query]
    by_model = {
        model: sorted(
            cell.context
            for cell in harness_cells
            if harness_cell(contexts[cell.context]).model == str(model)
        )
        for model in (MODEL, OTHER_MODEL)
    }
    assert [len(hashes) for hashes in by_model.values()] == [queries, queries]
    assert set(by_model[MODEL]).isdisjoint(by_model[OTHER_MODEL])
    for model in (MODEL, OTHER_MODEL):
        units = work.work[model]
        assert all(under_model(unit.context, model) for unit in units)
        harness_units = [unit for unit in units if unit.context.cell.kind == "harness"]
        assert len(harness_units) == 2 * queries
        assert {mode_of(unit.context) for unit in harness_units} == {"opencode"}
        for unit in units:
            assert unit.key == generation_key(
                unit.context.hash,
                model,
                given.sampling,
                given.code,
                given.reasoning,
                given.nudge.sha256,
                mode=mode_of(unit.context),
            )
    # One plain rule context and one start baseline per query, one harness rule context and one harness baseline per query and model.
    assert work.plan.contexts == queries + 2 * queries
    assert work.plan.baselines == queries + 2 * queries
    assert work.trajectories.trajectories[0].session_sha256 == SELECTED


# The selected trajectory's queries by ordinal, the turn each harness context ends on.
SELECTED_QUERY_OF = {
    1: "Now write the same list for the previous tag.",
    2: "Add a one-line heading above the list.",
    3: "Which change touched the parser?",
    4: "Reorder the list with the feature first.",
    5: "Drop the docs entry.",
}


def test_an_assembly_asks_once_per_position_and_model(tmp_path: Path) -> None:
    """A baseline asked by two placements of one query is one ask: the key is the position and the model."""

    root = run_tier(tmp_path)
    _, turns = session_turns(root)
    assembly = Assembly([], {}, {})
    ask = ask_of(root, turns, rule="")

    assembly.ask(ask)
    assembly.ask(ask)
    assembly.ask(ask_of(root, turns, rule="", model=OTHER_MODEL))

    assert len(assembly.asks) == 2
    assert Cell.model_fields["baseline"].description is not None


# A tool output the build cut, as a session stores one, between a call and the next human turn.
CUT = TruncatedText(
    kind="truncated", head="first lines\n", tail="\nlast lines", dropped_tokens=12
)


def cut_turns(
    root: Path, text: str | TruncatedText = CUT, role: MessageRole = "tool"
) -> list[RenderedTurn]:
    """Three turns rendered over the tier's measure: a human turn, an assistant call, and its result with `text` under `role`, the tool role or the user role a Claude Code session records a result under."""

    tier = read_tier(root)
    messages = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Run it.",
            tool_calls=[],
        ),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="",
            tool_calls=[ToolCall(name="run", arguments={"command": "ls"})],
        ),
        Message(
            role=role,
            kind="tool_result",
            provenance="recorded",
            text=text,
            tool_calls=[],
        ),
    ]

    return rendered(
        stripped_messages(messages), measure_of(tier.declared.tokenizer), FIRST
    )


def result_texts(document: list[dict[str, object]]) -> list[str]:
    """Every tool result's text in the document, in order."""

    texts: list[str] = []
    for record in document:
        if record["type"] != "step":
            continue

        step = record["step"]
        assert isinstance(step, dict)
        for action in step.get("actions", []):
            assert isinstance(action, dict)
            for part in action.get("output", []):
                assert isinstance(part, dict)
                texts.append(str(part["text"]))

    return texts


def test_a_cut_tool_output_rides_in_the_codex_trajectory_as_codex_writes_its_own_cut(
    tmp_path: Path,
) -> None:
    """Under Codex the cut goes out as Codex 0.180.0 cuts a tool output itself: the head, then the removed-tokens notice between two U+2026 ellipses, then the tail, never the bench's marker; the plain cell keeps the marker.

    The pin is verbatim's own rendering of Codex's cut (resumed/truncate.ts at main 02eafbc7,
    2027-01-02): a 12,000-byte text of H, M and T runs cut to a budget of 1,000 tokens kept
    2,000 bytes of each end around the notice for the 2,000 tokens removed, and a short text
    stayed whole; Codex's planner (utils/string/src/truncate.rs at rust-v0.180.0) writes the same
    marker. The expected text below is that sample, so a change of the marker's words, its
    ellipses or its unit reads red here.
    """

    sample = "H" * 2000 + "\u20262000 tokens truncated\u2026" + "T" * 2000
    part = TruncatedText(
        kind="truncated", head="H" * 2000, tail="T" * 2000, dropped_tokens=2000
    )
    assert native_text(part, NATIVE_GAPS["codex"]) == sample
    assert NATIVE_GAPS["codex"].version == "0.180.0"

    root = run_tier(tmp_path)
    turns = cut_turns(root)
    ask = ask_of(root, turns, model=grouped("gpt-6.3-astra"))
    assert ask.harness == "codex"

    document = document_of(ask, written_turns(turns))

    shown = "first lines\n\u202612 tokens truncated\u2026\nlast lines"
    assert result_texts(document) == [shown]
    assert "tokens dropped" not in atif_text(document)
    # The plain cell's rendering is untouched: the one renderer's marker, as the draft's transcript shows it.
    stored = Message(
        role="tool", kind="tool_result", provenance="recorded", text=CUT, tool_calls=[]
    )
    assert turns[2].text == rendered_text(stored)
    assert GAP_MARKER.format(dropped=12) in turns[2].text


@pytest.mark.parametrize(
    ("model", "harness"),
    [
        ("claude-opus-5", "claude-code"),
        ("qwen-3", "opencode"),
        ("gemini-4-neon", "antigravity"),
    ],
)
def test_a_harness_with_no_native_form_refuses_a_cut_tool_output_by_name_before_the_worker_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, harness: str
) -> None:
    """A harness whose own cut of a tool output is unmeasured, or states a figure the stored cut does not carry, refuses the cell at plan time by the ask, the harness and the reason, with no bench marker sent in its place and no worker started.

    The same trajectory with the output whole is written.

    Claude Code 2.1.358 cuts to a head-only preview naming the whole size in KB and a file
    (measured live: a 31,000-character output came back as its first 2KB), OpenCode 2.7.0 writes a
    note of lines and bytes with a file (tool-output.ts cutNote at v2.7.0), and Antigravity 1.6.7
    has no measured cut.
    """

    root = run_tier(tmp_path)
    turns = cut_turns(root)
    ask = ask_of(root, turns, model=grouped(model))
    assert ask.harness == harness

    with pytest.raises(RunError) as refused:
        document_of(ask, written_turns(turns))

    assert str(refused.value) == (
        f"trajectory 1 of 2: project_file under model example:{model}: a tool output the "
        f"build cut takes no native form here: {NO_NATIVE_GAP[ask.harness]}"
    )

    def never(*_: object, **__: object) -> Iterator[HarnessContext]:
        raise AssertionError("the worker ran before the cut was refused")

    monkeypatch.setattr(harness_module, "run_worker", never)
    rate = options(tmp_path / "out", ENDPOINT).rate
    with pytest.raises(RunError, match=r"takes no native form here"):
        derived([ask], measure_of("o200k_base"), rate, "tool", script=STAND_IN)

    whole = cut_turns(root, "first lines\nlast lines")
    document = document_of(
        ask_of(root, whole, model=grouped(model)), written_turns(whole)
    )
    assert result_texts(document) == ["first lines\nlast lines"]


@pytest.mark.parametrize("role", ["user", "tool"])
def test_a_cut_result_under_the_user_role_takes_the_native_form_or_refuses_like_one_under_the_tool_role(
    tmp_path: Path, role: MessageRole
) -> None:
    """A tool result a session records under the user role, as Claude Code's do, is the same result to the harness trajectory as one under the tool role: its cut goes out in Codex's own form and refuses by name under the three other harnesses.

    Both rendered from the stored messages with no id supplied by hand. The case a reader found:
    the user-role result's call went unpaired and the result was left out of the trajectory, so
    the cut reached no renderer and no refusal.
    """

    root = run_tier(tmp_path)
    turns = cut_turns(root, role=role)
    shown = "first lines\n\u202612 tokens truncated\u2026\nlast lines"

    codex = ask_of(root, turns, model=grouped("gpt-6.3-astra"))
    assert result_texts(document_of(codex, written_turns(turns))) == [shown]

    for model in ("claude-opus-5", "qwen-3", "gemini-4-neon"):
        with pytest.raises(RunError, match=r"takes no native form here"):
            document_of(ask_of(root, turns, model=grouped(model)), written_turns(turns))


def test_every_harness_has_its_native_gap_or_its_reason_and_the_gap_takes_the_count() -> (
    None
):
    """The four harnesses partition over the two tables, so a harness verbatim serves tomorrow, added to Served, lands in neither and fails here; every pinned marker takes the dropped count once and names where it was read.

    A dict typed over Served admits a missing key, so the type check passes a fifth harness and
    this assertion is what catches it.
    """

    assert set(NATIVE_GAPS) | set(NO_NATIVE_GAP) == set(SERVED)
    assert set(NATIVE_GAPS) & set(NO_NATIVE_GAP) == set()
    for gap in NATIVE_GAPS.values():
        assert gap.marker.count("{dropped}") == 1
        assert gap.version and gap.source


def test_a_cut_rendered_in_one_versions_form_refuses_a_request_derived_under_another(
    tmp_path: Path, scratch_temp: Path
) -> None:
    """The native form is pinned to the harness version it was measured at: a request verbatim derived under another version refuses the cell after the answer, while the same version passes and a trajectory with no cut passes under any version.

    The stand-in, which claims version 0.0.0, is refused end to end.
    """

    root = run_tier(tmp_path)
    turns = cut_turns(root)
    ask = ask_of(root, turns, model=grouped("gpt-6.3-astra"))
    steps = steps_of(document_of(ask, written_turns(turns)))
    answer = example_contexts()[0]
    pinned = answer.model_copy(
        update={"harness": HarnessId(name="codex", version="0.180.0")}
    )
    other = answer.model_copy(
        update={"harness": HarnessId(name="codex", version="0.181.0")}
    )

    checked(ask, pinned, steps)
    with pytest.raises(RunError) as refused:
        checked(ask, other, steps)

    assert str(refused.value) == (
        "trajectory 1 of 2: project_file under model example:gpt-6.3-astra: a cut tool "
        "output took the form of a harness version the request was not derived under"
    )
    whole = cut_turns(root, "first lines\nlast lines")
    checked(ask_of(root, whole, model=grouped("gpt-6.3-astra")), other, steps)

    rate = options(tmp_path / "out", ENDPOINT).rate
    with pytest.raises(
        RunError, match=r"a harness version the request was not derived under$"
    ):
        derived([ask], measure_of("o200k_base"), rate, "tool", script=STAND_IN)
    assert list(scratch_temp.iterdir()) == []

"""The harness cells: the cut trajectory as ATIF, the placement's file where the harness reads it, the request verbatim derives read back through the harness worker and checked as the cell's context, and that request as the generation sends it.

A harness cell's context is per model: the request follows the model string, so the contexts stage
asks the worker once per cell and model, and a baseline once per query, distance and model, the
same trajectory with no file laid. The worker runs one request at a time over one fixed workspace
path, so the working directory the harness prints is the same in every run and the context's hash
reproduces; the rate policy's retries and backoff cover a worker that dies, never a refusal, which
is final for its cell. Every refusal names the trajectory by its place, the placement, the model as
given and the refusal's kind from a closed set, with the worker's exit code where the worker
refused, never a word of the worker's and never a path of this machine.

A tool output the build cut goes into the trajectory as the harness itself cuts one, the form
records.NATIVE_GAPS pins per harness version, so the request carries no marker of the bench's; a
harness with no pinned form refuses the cell before the worker runs, and a request derived under
another version of a pinned harness refuses it after.
"""

import shlex
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Literal, assert_never

import yaml
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.shared_params import FunctionDefinition
from tenacity import Retrying, retry_if_exception

from thirdviewbench.contracts.failure_line import FailureLine
from thirdviewbench.contracts.harness import (
    SERVED,
    AbsentPath,
    HarnessContext,
    HarnessMessage,
    HarnessRequest,
    Home,
    InjectedOrigin,
    Origin,
    Part,
    PlacementFile,
    ReasoningPart,
    ResultPart,
    Served,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    TurnOrigin,
)
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.run import (
    HARNESS_PLACEMENTS,
    BaselinePosition,
    CellForm,
    Context,
    HarnessCell,
    Placement,
    PlainCell,
    Position,
    RatePolicy,
    RulePosition,
    ToolTurns,
)
from thirdviewbench.contracts.survey.run import Message, ToolCall
from thirdviewbench.data.survey.outputs.atif_store import (
    Document,
    document_records,
    trajectory_body,
    without_slots,
)
from thirdviewbench.data.survey.sources.records import (
    NATIVE_GAPS,
    NO_NATIVE_GAP,
    native_text,
)
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.retry import Retry
from thirdviewbench.run.replay.contexts import (
    Body,
    RenderedTurn,
    TokenMeasure,
    context_hash,
)
from thirdviewbench.run.replay.rule import rule_hash
from thirdviewbench.run.replay.tier import Pointer
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import (
    SCRIPTS,
    GroupedModel,
    WorkerError,
    generated_current,
    run_worker,
)

# The worker that derives the requests, the third bun worker under packages/gateway/src.
HARNESS_SCRIPT = SCRIPTS / "harness.mts"

# The harness a model's family runs under, by the first word of its id after any provider prefix: the owner's rule, every other family under OpenCode.
FAMILIES: tuple[tuple[str, Served], ...] = (
    ("claude", "claude-code"),
    ("gpt", "codex"),
    ("gemini", "antigravity"),
)
OTHER_FAMILY: Served = "opencode"

# The one history the cells are derived under: the project file rides with the first step, as one process from the start would have it.
HISTORY = "continuous"

# The skill this run lays, by name, where a harness lists skills; the rule is the skill's description,
# the line the listing shows.
SKILL_NAME = "reader-rule"
SKILL_FILE = f"{SKILL_NAME}/SKILL.md"

# Antigravity's customization folders under a directory, and the listing files and plug-in folder the
# derive reads in each (the bundle's AGENTS_DIRS; PLUGINS_MANIFEST, RULES_MANIFEST, SKILLS_MANIFEST,
# HOOKS_FILE, MCP_FILE, PLUGINS_DIR).
AGENTS_DIRS = (".agents", ".agent", "_agents", "_agent")
AGENTS_DIR_ENTRIES = (
    "plugins.json",
    "rules.json",
    "skills.json",
    "hooks.json",
    "mcp_config.json",
    "plugins",
)


@dataclass(frozen=True)
class Read:
    """One path a served harness reads under the workspace or the user home, as verbatim's own discovery reads it, and the placement this run lays there, None where it lays nothing.

    Attributes:
        home: the root the path is under.
        path: the path under that root, a file or a folder the harness reads.
        placement: the placement this run lays at the path, None for a path it reads and this run never lays.
    """

    home: Home
    path: str
    placement: Placement | None = None


# A row by its root, so the table below reads by path.
in_workspace = partial(Read, "workspace")
in_user_home = partial(Read, "user")

# The git configuration the derive reads under the user home for Claude Code and Codex (the bundle's
# userGitPaths: USER_FILES, USER_EXCLUDES_FILE, USER_ATTRIBUTES_FILE): a git identity reaches the context.
USER_GIT = (
    in_user_home(".config/git/config"),
    in_user_home(".gitconfig"),
    in_user_home(".config/git/ignore"),
    in_user_home(".config/git/attributes"),
)

# Every path each served harness reads under the shared workspace and user home, the repository markers
# its discovery checks included: the one table behind the lay and the absent list. Its source of truth is
# the installed verbatim bundle's own discovery (the constant or function each row names, in dist/index.js
# at the pinned build), never the gaps pages' prose; tests/test_run_harness_reads.py runs the AST walk in
# tests/helpers/workers/discovery-reads.mts over the installed bundle and holds this table to what it
# reads, so a build that changes its discovery reads red there. The placement this run lays at a path sits
# beside it, so a new placement kind enters the lay and the absent list at once; a request's absent list is
# the union over every harness less what it lays, so a leftover of one harness cannot feed another's
# context. verbatim's T529, a public per-harness export of these paths, replaces this table when a build
# carries it.
READS: dict[Served, tuple[Read, ...]] = {
    "claude-code": (
        in_workspace("CLAUDE.md", "project_file"),  # PROJECT_FILES[0], projectPaths
        in_workspace(".claude/CLAUDE.md"),  # PROJECT_FILES[1]
        in_workspace("AGENTS.md"),  # AGENTS_FILE, the fallback with no CLAUDE.md
        in_workspace("CLAUDE.local.md"),  # UNMEASURED_FILES[0], refused on presence
        in_workspace(".claude/AGENTS.md"),  # UNMEASURED_FILES[1]
        in_workspace(".claude/rules"),  # WORKSPACE_RULES_DIR
        in_workspace(".claude/agents"),  # WORKSPACE_AGENTS_DIR, placementAgents
        in_workspace(f".claude/skills/{SKILL_FILE}", "skill"),  # WORKSPACE_SKILLS_DIR
        in_workspace(".claude/settings.json", "every_turn_hook"),  # SETTINGS_FILE
        in_workspace(".claude/settings.local.json"),  # LOCAL_SETTINGS_FILE
        in_workspace(".mcp.json"),  # PROJECT_MCP_FILE
        in_workspace(".git"),  # repositoryMarkers: GIT_MARKER, the git slot's reading
        in_user_home(".claude/CLAUDE.md"),  # DEFAULT_CONFIG_DIR/USER_FILE
        in_user_home(".claude/rules"),  # DEFAULT_CONFIG_DIR/USER_RULES_DIR
        in_user_home(".claude/agents"),  # CONFIG_AGENTS_DIR, placementAgents
        in_user_home(".claude/skills"),  # CONFIG_SKILLS_DIR
        in_user_home(".claude/settings.json"),  # SETTINGS_FILE
        in_user_home(".claude/projects"),  # PROJECTS_DIR, the memory files under it
        in_user_home(".claude.json"),  # CONFIG_FILE
        *USER_GIT,  # userGitPaths
    ),
    "codex": (
        in_workspace("AGENTS.md", "project_file"),  # AGENTS_FILES[1], projectDocuments
        in_workspace("AGENTS.override.md"),  # AGENTS_FILES[0]
        in_workspace(".codex/hooks.json"),  # PROJECT_LAYER_DIR/HOOKS_FILE2
        in_workspace(".codex/config.toml"),  # PROJECT_LAYER_DIR/CONFIG_FILE2
        in_workspace(".codex/skills"),  # PROJECT_SKILLS
        in_workspace(".agents/skills"),  # AGENTS_SKILLS
        in_workspace(".git"),  # repositoryMarkers: GIT_MARKER, the repository metadata
        in_user_home(".codex/AGENTS.override.md"),  # DEFAULT_HOME_DIR/AGENTS_FILES[0]
        in_user_home(".codex/AGENTS.md"),  # AGENTS_FILES[1], homeInstructions
        in_user_home(".codex/hooks.json"),  # HOOKS_FILE2
        in_user_home(".codex/config.toml"),  # CONFIG_FILE2
        in_user_home(".codex/skills"),  # USER_SKILLS
        in_user_home(".codex/installation_id"),  # INSTALLATION_FILE
        in_user_home(".agents/skills"),  # AGENTS_SKILLS under the user home
        *USER_GIT,  # userGitPaths
    ),
    "opencode": (
        in_workspace("AGENTS.md", "project_file"),  # the instruction names
        in_workspace("CLAUDE.md"),  # read after AGENTS.md
        in_workspace(".claude"),  # the discovery's candidate folders
        in_workspace(".agents"),
        in_workspace(".opencode"),
        in_workspace("opencode.json"),  # the configuration names
        in_workspace("opencode.jsonc"),
        in_workspace(
            ".git"
        ),  # repositoryMarkers: REPOSITORY_MARKERS2, the project's vcs
        in_workspace(".hg"),
        in_user_home(".config/opencode/AGENTS.md"),  # GLOBAL_INSTRUCTIONS
        in_user_home(".claude/CLAUDE.md"),
        in_user_home(".claude/skills"),  # HOME_SKILL_ROOTS
        in_user_home(".agents/skills"),
        in_user_home(".config/opencode/skill"),
        in_user_home(".config/opencode/skills"),
        in_user_home(".config/opencode/opencode.json"),  # under CONFIG_DIR3
        in_user_home(".config/opencode/opencode.jsonc"),
        in_user_home(".gitconfig"),  # GIT_CONFIGURATION_PATHS
        in_user_home(".config/git/config"),
    ),
    "antigravity": (
        in_workspace("AGENTS.md", "project_file"),  # RULE_FILES[0]
        in_workspace("GEMINI.md"),  # RULE_FILES[1]
        in_workspace(".agents/AGENTS.md"),  # DOT_AGENTS_RULE_FILES
        in_workspace(".agents/GEMINI.md"),
        in_workspace(".agent/rules"),  # SCOPED_RULE_DIRS
        in_workspace(".agents/rules"),
        in_workspace(".agent/skills"),  # SCOPED_SKILL_ROOTS[0]
        in_workspace(f".agents/skills/{SKILL_FILE}", "skill"),  # SCOPED_SKILL_ROOTS[1]
        in_workspace(".gemini/config.json"),  # REPOSITORY_CONFIG
        in_workspace(
            ".git"
        ),  # repositoryMarkers: REPOSITORY_MARKERS, the discovery's root
        in_workspace(".jj"),
        *(
            in_workspace(f"{folder}/{entry}")  # AGENTS_DIRS by AGENTS_DIR_ENTRIES
            for folder in AGENTS_DIRS
            for entry in AGENTS_DIR_ENTRIES
        ),
        in_user_home(".gemini/AGENTS.md"),  # GLOBAL_RULE_FILES
        in_user_home(".gemini/GEMINI.md"),
        in_user_home(".gemini/config/AGENTS.md"),
        in_user_home(".gemini/config/GEMINI.md"),
        in_user_home(".gemini/config/rules"),  # GLOBAL_RULE_DIR
        in_user_home(".gemini/antigravity-cli/skills"),  # CLI_SKILL_ROOTS
        in_user_home(".gemini/skills"),
        in_user_home(".gemini/config/skills"),  # PERSONAL_SKILL_ROOTS
        in_user_home(".agents/skills"),
        in_user_home(".gemini/config/hooks.json"),  # CONFIG_DIR2/HOOKS_FILE
        in_user_home(".gemini/config/mcp_config.json"),  # CONFIG_DIR2/MCP_FILE
    ),
}

# Why a harness placement is not laid under a derived request, one of three fixed sentences.
Why = Literal[
    "the harness reads its memory under a project slug of the workspace, which verbatim settles and this run does not lay",
    "no skills folder of the harness is known to this run",
    "no hook file of the harness is known to this run",
]
MEMORY_UNLAID: Why = "the harness reads its memory under a project slug of the workspace, which verbatim settles and this run does not lay"
NO_SKILLS: Why = "no skills folder of the harness is known to this run"
NO_HOOK: Why = "no hook file of the harness is known to this run"

# The pairs of placement and harness this run lays no file for, each with its sentence; a pair outside the table is
# laid. Claude Code's hook is laid and verbatim refuses it under a derived request by name (build 872: a hook's output
# is added beside the prompt and the derive starts no hook outside the process), as codex and opencode refuse the
# continuous history by name, so those cells end at the worker, whose own failure line names the library's class,
# and the plan ends on the worker's refusal by its kind and exit code, never here.
UNLAID: dict[tuple[Placement, Served], Why] = {
    **dict.fromkeys(
        [
            (placement, harness)
            for placement in ("memory_index", "memory_body")
            for harness in SERVED
        ],
        MEMORY_UNLAID,
    ),
    ("skill", "codex"): NO_SKILLS,
    ("skill", "opencode"): NO_SKILLS,
    ("every_turn_hook", "codex"): NO_HOOK,
    ("every_turn_hook", "opencode"): NO_HOOK,
    ("every_turn_hook", "antigravity"): NO_HOOK,
}

# How the skill's frontmatter is refused when PyYAML's own reading of it differs from what was written: a defect of the
# serializer, never of a rule, said in fixed words.
SKILL_UNWRITTEN = "the skill's frontmatter does not read back as written"

# How a harness placement under the user tool-turn form is refused: the harness's request goes out as verbatim rendered it, its calls in the API's structure, which the user form would respell.
USER_FORM_REFUSED = "--tool-turns user: a harness placement sends the harness's request as rendered, under the tool form alone"

# The instant every harness trajectory and its first step start at: the stored sessions keep no instant, and the harness's session file needs one, equal on both.
EPOCH = "1970-01-01T00:00:00Z"

# The harness whose session runs under a provider entry, named before a slash in its model string: the trajectory's agent model carries that provider, since a bare name is listed by several gateway entries of its catalog and verbatim refuses to pick one.
PROVIDER_HARNESS: Served = "opencode"

# What joins a request's system blocks into the one system message the generation sends, verbatim's own separator.
BLOCK_SEPARATOR = "\n\n"

# What joins the text parts of one message or result into the one string the generation sends.
PART_SEPARATOR = "\n"


@dataclass(frozen=True)
class HarnessAsk:
    """One request of the worker: a rule cell of a harness placement, or the harness baseline of its query, distance and model.

    Attributes:
        position: the cell, or the baseline position of the harness family.
        model: the model the request is derived under, on its group.
        harness: the harness the model's family runs under.
        body: the cut trajectory to the distance.
        query: the turn's text.
        rule: the rule text placed, empty for a baseline.
        placement: where the rule goes, None for a baseline.
        pointer: the trajectory, for the place a line names it by.
        recorded_model: the model the trajectory's own session records, None where its source records none.
    """

    position: Position
    model: GroupedModel
    harness: Served
    body: Body
    query: str
    rule: str
    placement: Placement | None
    pointer: Pointer
    recorded_model: str | None


class HarnessRefusal(StrEnum):
    """Every reason a harness cell is refused for, before the worker is asked, once it answered, or once it left, each one fixed sentence: the one form every refusal of a cell takes.

    A {0}-style slot takes a figure or a closed word, an enum's member, alone.
    """

    NOT_LAID = "no file of this run lays the placement for the harness"
    CUT_UNRENDERED = "a tool output the build cut takes no native form here: {0}"
    CUT_VERSION = "a cut tool output took the form of a harness version the request was not derived under"
    STEP_UNMAPPED = "step {0} of {1} is in no message of the request"
    RULE_ABSENT = "the rule is in no text of the request"
    HOME_NAMED = "a text of the request names this machine's home"
    INEXACT = "the profile is not exact under the continuous history"
    WORKER_REFUSED = "the harness worker refused the cell, exit {0}"
    WORKER_LEFT = "the harness worker left no answer past the retries, exit {0}"
    WORKER_FAILED = "the harness worker failed past the last cell, exit {0}"


def refusal(
    place: str,
    placement: Placement | None,
    endpoint: str,
    model: str,
    kind: HarnessRefusal,
    *atoms: int | StrEnum,
) -> RunError:
    """The one refusal of a harness cell: the trajectory's place, the placement or the baseline, the model as given as NAME:model, then the kind's sentence with its figures or closed words.

    The atoms come one by one, never the ask or its model whole, so every line is made of a
    position, a closed word, the operator's own argument and a figure.
    """

    laid = "harness baseline" if placement is None else placement

    return RunError(
        f"{place}: {laid} under model {endpoint}:{model}: {kind.format(*atoms)}"
    )


def harness_of(model: str) -> Served:
    """The harness a model runs under, by its family: the first word of its id after any provider prefix, claude under Claude Code, gpt under Codex, gemini under Antigravity, any other under OpenCode."""

    name = model.rsplit("/", 1)[-1].lower()
    for prefix, harness in FAMILIES:
        if name.startswith(prefix):
            return harness

    return OTHER_FAMILY


def unlaid(
    placements: Sequence[Placement], models: Sequence[GroupedModel]
) -> str | None:
    """Why the run cannot lay a harness placement for a model's harness, the first such pair in the flags' order, None when every pair is laid."""

    for placement in placements:
        if placement not in HARNESS_PLACEMENTS:
            continue

        for model in models:
            harness = harness_of(model.id)
            why = UNLAID.get((placement, harness))
            if why is not None:
                return f"--placement {placement}: {harness}, the harness of model {model.endpoint}:{model.id}: {why}"

    return None


def form_refusal(placements: Sequence[Placement], form: ToolTurns) -> str | None:
    """Why the run cannot send a harness placement under the tool-turn form named, None under the tool form or with no harness placement."""

    if form == "user" and HARNESS_PLACEMENTS & set(placements):
        return USER_FORM_REFUSED

    return None


def baseline_position(position: RulePosition) -> BaselinePosition:
    """The harness baseline a rule cell stands against: its trajectory, query and distance under the harness family."""

    return BaselinePosition(
        kind="baseline",
        session_sha256=position.session_sha256,
        query=position.query,
        family="harness",
        distance=position.distance,
    )


def skill_text(rule: str) -> str:
    """A SKILL.md whose frontmatter names the skill and describes it by the rule's first line, the mapping serialized through PyYAML and read back, never quoted by hand, so a heading marker or a colon in the line reads back whole; the body is the rule.

    Raises:
        RunError: the frontmatter does not read back as written, in fixed words.
    """

    line = rule.splitlines()[0] if rule else ""
    front = {"name": SKILL_NAME, "description": line}
    text = yaml.safe_dump(front, sort_keys=False, allow_unicode=False)
    if yaml.safe_load(text) != front:
        raise RunError(SKILL_UNWRITTEN)

    return f"---\n{text}---\n\n{rule}\n"


def hook_settings(rule: str) -> str:
    """Claude Code's settings with one hook on every user prompt, a command that prints the rule."""

    hook = {"type": "command", "command": f"printf '%s' {shlex.quote(rule)}"}
    settings = {"hooks": {"UserPromptSubmit": [{"hooks": [hook]}]}}

    return dumps(settings, indent=2) + "\n"


def placement_files(ask: HarnessAsk) -> list[PlacementFile]:
    """The files laid for the ask's placement under its harness, at the path READS gives that placement for the harness, the rule where the placement puts it: the project file whole, the skill, the hook; none for a baseline.

    The plan refuses a pair this run lays no file for before the tier is read; here a pair with no
    path in READS, which UNLAID names, is refused through the one refusal form, so the door stays
    closed however the ask was made.

    Raises:
        RunError: no file of this run lays the placement for the harness, by the ask's place, placement and model.
    """

    placement = ask.placement
    if placement is None or not ask.rule:
        return []

    rule = ask.rule
    for read in READS[ask.harness]:
        if read.placement != placement:
            continue
        if placement == "project_file":
            content = f"{rule}\n"
        elif placement == "skill":
            content = skill_text(rule)
        else:
            content = hook_settings(rule)

        return [PlacementFile(home=read.home, path=read.path, content=content)]

    place = ask.pointer.place()
    endpoint = ask.model.endpoint
    model = ask.model.id
    raise refusal(place, placement, endpoint, model, HarnessRefusal.NOT_LAID)


def message_of(turn: RenderedTurn, text: str) -> Message:
    """A cut turn as the survey's message the ATIF writer takes: its role, kind and provenance as the row had them, `text` as its text, its calls by name and arguments."""

    return Message(
        role=turn.role,
        text=text,
        tool_calls=[
            ToolCall(name=call.name, arguments=call.arguments) for call in turn.calls
        ],
        kind=turn.kind,
        provenance=turn.provenance,
    )


def written_indexes(turns: Sequence[RenderedTurn]) -> list[int]:
    """The indexes of the turns the harness trajectory carries, two kinds left out.

    A tool result whose call is open on no assistant turn before it, by the id it answers: the
    cut took its call away, it is a second result for one call, or no call preceded it; no harness
    session holds a result with no call, and a result stays with its own call, so a cut that takes
    the first of a turn's calls leaves the second its own result. And a turn with no words and no
    call, which is no message, as the posting seam has it. Every result carries the id paired()
    gave it by kind, under either role; RenderedTurn refuses one without at construction.
    """

    kept: list[int] = []
    open_calls: set[str] = set()
    for index, turn in enumerate(turns):
        if turn.kind == "tool_result":
            if turn.call_id is None or turn.call_id not in open_calls:
                continue

            open_calls.discard(turn.call_id)
        elif not turn.text and not turn.calls:
            continue
        elif turn.kind == "assistant":
            open_calls = {call.id for call in turn.calls}
        else:
            open_calls = set()

        kept.append(index)

    return kept


def written_turns(turns: Sequence[RenderedTurn]) -> list[RenderedTurn]:
    """The turns the harness trajectory carries, by written_indexes."""

    return [turns[index] for index in written_indexes(turns)]


def haystack_steps(body: Body) -> set[int]:
    """The steps of the written trajectory the haystack contributes: the writer gives one step per kept turn that is no tool result, a result folding into its call's step, and the body's first `stacked` turns are the haystack's."""

    steps: set[int] = set()
    step = 0
    for index in written_indexes(body.turns):
        if body.turns[index].kind == "tool_result":
            continue

        step += 1
        if index < body.stacked:
            steps.add(step)

    return steps


def provider_of(ask: HarnessAsk) -> str | None:
    """The provider entry the session runs under, for the harness that reads one: the model string's word before its slash; None for the other harnesses or a model string with no slash."""

    if ask.harness != PROVIDER_HARNESS or "/" not in ask.model.id:
        return None

    return ask.model.id.split("/", 1)[0]


def harness_texts(ask: HarnessAsk, turns: Sequence[RenderedTurn]) -> list[str]:
    """Each turn's text as the harness's trajectory carries it: as rendered, and a tool output the build cut in the harness's own form through native_text, where a real session of the harness would have cut it itself, never the plain cell's marker.

    Raises:
        RunError: a turn carries a cut and the harness has no native form pinned, said by the ask, the harness's sentence and the reason.
    """

    gap = NATIVE_GAPS.get(ask.harness)
    texts: list[str] = []
    for turn in turns:
        if turn.cut is None:
            texts.append(turn.text)
        elif gap is None:
            raise refusal(
                ask.pointer.place(),
                ask.placement,
                ask.model.endpoint,
                ask.model.id,
                HarnessRefusal.CUT_UNRENDERED,
                NO_NATIVE_GAP[ask.harness],
            )
        else:
            texts.append(native_text(turn.cut, gap))

    return texts


def cut_rendered(ask: HarnessAsk) -> bool:
    """Whether the ask's written trajectory carries a tool output the build cut, rendered in the harness's own form of one version."""

    return any(turn.cut is not None for turn in written_turns(ask.body.turns))


def document_of(ask: HarnessAsk, turns: Sequence[RenderedTurn]) -> list[Document]:
    """The cut trajectory as the records of an ATIF trajectories document for the harness, the turns as steps through the store's one writer.

    Every agent step carries its token counts; the trajectory and its first step start at EPOCH;
    the agent is named after the source with the recorded model and, for the harness that runs
    under a provider entry, that provider; no bench slot rides along; a cut tool output is in the
    harness's own form, by harness_texts.

    Raises:
        RunError: a turn carries a cut and the harness has no native form pinned, said by the ask.
    """

    body = {
        **trajectory_body(
            ask.pointer.source, ask.recorded_model, provider=provider_of(ask)
        ),
        "start_time": EPOCH,
    }
    texts = harness_texts(ask, turns)
    records = document_records(
        [message_of(turn, text) for turn, text in zip(turns, texts, strict=True)],
        trajectory_id=ask.pointer.id,
        body=body,
        tokens=[turn.tokens for turn in turns],
        start_time=EPOCH,
    )

    return [without_slots(record.model_dump(mode="json")) for record in records]


def steps_of(document: Sequence[Document]) -> int:
    """How many steps the document holds, the count every one of its messages must map back to."""

    return sum(1 for record in document if record["type"] == "step")


def atif_text(document: Sequence[Document]) -> str:
    """The document's text: one JSON line per record."""

    return "".join(dumps(record) + "\n" for record in document)


def absent_of(files: Sequence[PlacementFile]) -> list[AbsentPath]:
    """Every path any served harness reads under the workspace or the user home, less the paths `files` lay: what the worker must find empty before the derive, so a leftover of one harness, or any foreign file, reaches no context."""

    laid = {(file.home, file.path) for file in files}
    paths = sorted(
        {(read.home, read.path) for reads in READS.values() for read in reads} - laid
    )

    return [AbsentPath(home=home, path=path) for home, path in paths]


def request_of(ask: HarnessAsk, atif: Path) -> HarnessRequest:
    """The worker's request for the ask: the ATIF file, the harness, the model under test, the turn, the history, the placement's files, and every path any served harness reads that this request lays nothing at, which must hold no file."""

    files = placement_files(ask)

    return HarnessRequest(
        atif=str(atif),
        harness=ask.harness,
        model=ask.model.id,
        turn=ask.query,
        history=HISTORY,
        files=files,
        absent=absent_of(files),
    )


def part_texts(parts: Sequence[Part] | Sequence[ResultPart]) -> list[str]:
    """Every text a list of parts carries, in order: a text part's, a call as its name and arguments, a result's parts, a reasoning part's; an image or an opaque part none."""

    texts: list[str] = []
    for part in parts:
        if isinstance(part, TextPart | ReasoningPart):
            texts.append(part.text)
        elif isinstance(part, ToolCallPart):
            arguments = (
                part.arguments_text if part.arguments is None else dumps(part.arguments)
            )
            texts.append(f"{part.name}({arguments})")
        elif isinstance(part, ToolResultPart):
            texts.extend(part_texts(part.parts or []))

    return texts


def message_texts(message: HarnessMessage) -> str:
    """One message's texts joined, what the measure counts for it."""

    return PART_SEPARATOR.join(part_texts(message.parts))


def step_named(origin: Origin | None) -> int | None:
    """The step an origin names, None for none, the turn or an injected block."""

    if origin is None or isinstance(origin, TurnOrigin | InjectedOrigin):
        return None

    return origin.step


def step_of(message: HarnessMessage) -> int | None:
    """The step the message was rendered from, None for the turn or an injected block."""

    return step_named(message.origin)


def steps_in(context: HarnessContext) -> set[int]:
    """Every step the request's messages and parts name in their origins."""

    found: set[int] = set()
    for message in context.messages:
        for origin in [message.origin, *(part.origin for part in message.parts)]:
            step = step_named(origin)
            if step is not None:
                found.add(step)

    return found


def texts_of(context: HarnessContext) -> list[str]:
    """Every text the request carries, the system blocks first, then each message's parts."""

    return [block.text for block in context.system] + [
        text for message in context.messages for text in part_texts(message.parts)
    ]


def checked(ask: HarnessAsk, context: HarnessContext, steps: int) -> None:
    """The returned context held to the ask: every step of the cut trajectory named in the map, the rule present in the request where a file was laid, no text naming this machine's home, and the profile exact.

    Where a cut tool output was rendered in the harness's own form, the harness is at the version
    that form was measured at.

    Raises:
        RunError: a check fails, said by the ask and the check.
    """

    named = steps_in(context)
    place = ask.pointer.place()
    placement = ask.placement
    endpoint = ask.model.endpoint
    model = ask.model.id
    missing = [step for step in range(1, steps + 1) if step not in named]
    if missing:
        raise refusal(
            place,
            placement,
            endpoint,
            model,
            HarnessRefusal.STEP_UNMAPPED,
            missing[0],
            steps,
        )

    texts = texts_of(context)
    if ask.rule and not any(ask.rule in text for text in texts):
        raise refusal(place, placement, endpoint, model, HarnessRefusal.RULE_ABSENT)

    home = str(Path.home())
    if any(home in text for text in texts):
        raise refusal(place, placement, endpoint, model, HarnessRefusal.HOME_NAMED)

    if not context.profile.exact:
        raise refusal(place, placement, endpoint, model, HarnessRefusal.INEXACT)

    gap = NATIVE_GAPS.get(ask.harness)
    if gap is not None and cut_rendered(ask) and context.harness.version != gap.version:
        raise refusal(place, placement, endpoint, model, HarnessRefusal.CUT_VERSION)


def rule_index(ask: HarnessAsk, context: HarnessContext) -> int | None:
    """The message the rule's first copy sits in, by index, None where it sits in a system block or nowhere; a baseline measures from the start."""

    if not ask.rule:
        return None

    if any(ask.rule in block.text for block in context.system):
        return None

    for index, message in enumerate(context.messages):
        if ask.rule in message_texts(message):
            return index

    return None


def harness_context(
    ask: HarnessAsk, context: HarnessContext, measure: TokenMeasure, form: ToolTurns
) -> Context:
    """The cell's context over the worker's answer: the harness cell under the model, hashed with the tool-turn form, and every figure counted over the request's texts under the measure.

    The distance runs from the rule's message, or the start, to the message before the turn;
    the haystack's share is the messages whose steps the body stacked.
    """

    cell = HarnessCell(
        kind="harness", model=f"{ask.model.endpoint}:{ask.model.id}", harness=context
    )
    counts = measure.count(
        [BLOCK_SEPARATOR.join(block.text for block in context.system)]
        + [message_texts(message) for message in context.messages]
    )
    system, messages = counts[0], counts[1:]
    start = rule_index(ask, context) or 0
    haystack = haystack_steps(ask.body)
    stacked = sum(
        count
        for message, count in zip(context.messages, messages, strict=True)
        if step_of(message) in haystack
    )

    return Context(
        hash=context_hash(cell, form=form),
        tool_turns=form,
        cell=cell,
        tokens=system + sum(messages),
        measured=sum(messages[start:-1]),
        haystack_tokens=stacked,
        haystack=ask.body.haystack,
        trimmed=ask.body.trimmed,
        rule_hash=rule_hash(ask.rule) if ask.rule else None,
    )


def refused_index(
    start: int, *, answered: int, report: FailureLine | None, count: int
) -> int | None:
    """Which ask a worker failure names: the refused request's, counted from the ask the run began at; the first ask left unanswered when the worker left naming none; None when it named none and every ask was answered, a failure past the last cell."""

    if report is not None and report.request is not None:
        return start + report.request - 1

    return answered if answered < count else None


def worker_failure(code: int) -> RunError:
    """The refusal of a worker failure that names no cell: the worker failed past the last answer, its own form with no place, placement or model, since no ask is behind it."""

    return RunError(HarnessRefusal.WORKER_FAILED.format(code))


def worker_kind(report: FailureLine | None) -> HarnessRefusal:
    """How a worker failure is refused: a line naming its request is a refusal of that cell, anything else the worker leaving."""

    if report is not None and report.request is not None:
        return HarnessRefusal.WORKER_REFUSED

    return HarnessRefusal.WORKER_LEFT


def derived(
    asks: Sequence[HarnessAsk],
    measure: TokenMeasure,
    rate: RatePolicy,
    form: ToolTurns,
    *,
    script: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Context]:
    """Every ask's context, in the asks' order, through the harness worker.

    The cut trajectories are written as ATIF files under a folder of the run's own, removed once
    the worker is done; the requests go to one worker run; each answer is checked and made the
    cell's context.

    A worker that dies, or ends on a timeout, is run again from the first unanswered ask after the
    policy's wait, up to its retries; a refusal is final for its cell and ends the plan on it.

    Args:
        asks: the cells and baselines to derive.
        measure: the tier's tokenizer, which counts the request's texts.
        rate: the run's rate policy, whose retries and backoff cover a worker that dies.
        form: the run's tool-turn form, part of every context's hash.
        script: the worker, HARNESS_SCRIPT unless a test names a stand-in.
        sleep: where the wait before a rerun sleeps.

    Raises:
        RunError: a refusal, a check that fails, or a worker that died past the retries, said by the ask.
        StaleGeneratedError: generated/ is behind the contracts.
        OSError: a file cannot be written.
    """

    generated_current()
    worker = HARNESS_SCRIPT if script is None else script
    retry = Retry(
        retries=rate.retries, backoff=rate.backoff_seconds, cap=rate.backoff_cap_seconds
    )
    contexts: list[Context] = []
    with tempfile.TemporaryDirectory() as folder:
        documents = [document_of(ask, written_turns(ask.body.turns)) for ask in asks]
        requests = []
        for number, (ask, document) in enumerate(zip(asks, documents, strict=True), 1):
            path = Path(folder) / f"{number}.atif.jsonl"
            path.write_text(atif_text(document), encoding="utf-8")
            requests.append(request_of(ask, path))

        started = [0]

        def attempt() -> None:
            started[0] = len(contexts)
            for answer in run_worker(
                worker, [], requests[started[0] :], HarnessContext
            ):
                ask = asks[len(contexts)]
                checked(ask, answer, steps_of(documents[len(contexts)]))
                contexts.append(harness_context(ask, answer, measure, form))

        def again(failure: BaseException) -> bool:
            return isinstance(failure, WorkerError) and failure.failure != "refusal"

        try:
            for attempting in Retrying(
                stop=retry.stop(),
                wait=retry.schedule(),
                retry=retry_if_exception(again),
                sleep=sleep,
                reraise=True,
            ):
                with attempting:
                    attempt()
        except WorkerError as error:
            index = refused_index(
                started[0], answered=len(contexts), report=error.report, count=len(asks)
            )
            if index is None:
                refuse(worker_failure(error.code))

            ask = asks[index]
            place = ask.pointer.place()
            endpoint = ask.model.endpoint
            refuse(
                refusal(
                    place,
                    ask.placement,
                    endpoint,
                    ask.model.id,
                    worker_kind(error.report),
                    error.code,
                )
            )

    return contexts


def query_of(cell: CellForm) -> str:
    """The query as the cell sent it: the plain cell's last message, or the harness request's turn, the last message's text parts the turn rendered; a cell of any other kind is unreachable by the contract and refused here."""

    match cell:
        case PlainCell():
            return cell.messages[-1].content
        case HarnessCell():
            last = cell.harness.messages[-1]
            own = [
                part.text
                for part in last.parts
                if isinstance(part, TextPart)
                and (part.origin is None or isinstance(part.origin, TurnOrigin))
            ]

            return PART_SEPARATOR.join(own)
        case _:
            assert_never(cell)


def image_param(part: Part) -> ChatCompletionContentPartImageParam | None:
    """An image part as the chat API's image content part, None for any other part."""

    if part.type != "image":
        return None

    source = part.source
    url = (
        source.url
        if source.kind == "url"
        else f"data:{source.media_type};base64,{source.data}"
    )

    return ChatCompletionContentPartImageParam(type="image_url", image_url={"url": url})


def content_of(
    parts: Sequence[Part] | Sequence[ResultPart],
) -> list[ChatCompletionContentPartParam]:
    """The content parts of a user message or a result: its texts and images in order; a reasoning, call, result or opaque part none."""

    content: list[ChatCompletionContentPartParam] = []
    for part in parts:
        if part.type == "text":
            content.append(
                ChatCompletionContentPartTextParam(type="text", text=part.text)
            )
            continue

        image = image_param(part)
        if image is not None:
            content.append(image)

    return content


def user_params(message: HarnessMessage) -> list[ChatCompletionMessageParam]:
    """A user message as the chat API's params: each tool result a tool message answering its call, the texts and images around them one user message each, in the parts' order."""

    params: list[ChatCompletionMessageParam] = []
    pending: list[Part] = []

    def flush() -> None:
        content = content_of(pending)
        pending.clear()
        if content:
            params.append(ChatCompletionUserMessageParam(role="user", content=content))

    for part in message.parts:
        if part.type != "tool_result":
            pending.append(part)
            continue

        flush()
        text = PART_SEPARATOR.join(part_texts(part.parts or []))
        params.append(
            ChatCompletionToolMessageParam(
                role="tool", content=text, tool_call_id=part.call_id
            )
        )

    flush()
    return params


def assistant_param(message: HarnessMessage) -> ChatCompletionAssistantMessageParam:
    """An assistant message as the chat API's param: its texts as the content, its calls as function tool calls with their arguments as JSON text, its reasoning and opaque parts left out, which the chat route has no slot for."""

    texts = [part.text for part in message.parts if part.type == "text"]
    param = ChatCompletionAssistantMessageParam(
        role="assistant", content=PART_SEPARATOR.join(texts)
    )
    calls = [
        ChatCompletionMessageFunctionToolCallParam(
            id=part.id,
            type="function",
            function={
                "name": part.name,
                "arguments": part.arguments_text
                if part.arguments is None
                else dumps(part.arguments),
            },
        )
        for part in message.parts
        if part.type == "tool_call"
    ]
    if calls:
        param["tool_calls"] = calls

    return param


def harness_messages(context: HarnessContext) -> list[ChatCompletionMessageParam]:
    """The harness's request as the chat API's messages: the system blocks joined as one system message, then each message by its side."""

    params: list[ChatCompletionMessageParam] = []
    if context.system:
        text = BLOCK_SEPARATOR.join(block.text for block in context.system)
        params.append(ChatCompletionSystemMessageParam(role="system", content=text))
    for message in context.messages:
        if message.role == "assistant":
            params.append(assistant_param(message))
        else:
            params.extend(user_params(message))

    return params


def harness_tools(context: HarnessContext) -> list[ChatCompletionFunctionToolParam]:
    """The harness's tool list as the chat API's function tools, each with its description and parameters where the harness gave them; a provider-hosted opaque tool has no function form and is left out."""

    tools: list[ChatCompletionFunctionToolParam] = []
    for tool in context.tools:
        if tool.type != "function":
            continue

        function = FunctionDefinition(name=tool.name)
        if tool.description is not None:
            function["description"] = tool.description
        if tool.parameters is not None:
            parameters: dict[str, object] = dict(tool.parameters.items())
            function["parameters"] = parameters
        tools.append(
            ChatCompletionFunctionToolParam(type="function", function=function)
        )

    return tools

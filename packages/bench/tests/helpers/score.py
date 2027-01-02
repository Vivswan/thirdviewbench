"""The scoring's hand-written set: three run folders in the runner's own record shapes with the graders' votes beside each, composed from one outcome letter per cell under pytest's temp root, so each rule of the scoring has a cell that shows it.

Two models, two agentic profiles and one chat profile, three trajectories of one query each, the six
distance points and three judges. tests/data/score/score.yaml pins what the command makes of them,
byte for byte; nothing here was recorded from a real session or route.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

from helpers.code import CODE
from helpers.endpoint import GROUP, grouped

from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import Reasoning, Setting
from thirdviewbench.contracts.run import (
    BaselinePosition,
    ByCount,
    Calls,
    Cell,
    Context,
    Generation,
    PlainCell,
    Position,
    RatePolicy,
    RulePosition,
    RuleSet,
    RunPlan,
    Sampling,
    SelectedTrajectory,
    Sent,
    SentSystem,
    SentUser,
    StatusFailure,
    TokenUsage,
    Trajectories,
)
from thirdviewbench.contracts.score import DISTANCE_POINTS
from thirdviewbench.contracts.votes import Modality, Vote
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.data.build.text.truncation import REFERENCE
from thirdviewbench.profile.graders.run import VOTES_FILE
from thirdviewbench.run.replay.contexts import context_hash
from thirdviewbench.run.replay.store import (
    CELLS_FILE,
    CONTEXTS_FOLDER,
    PLAN_FILE,
    TRAJECTORIES_FILE,
    generation_key,
    generation_path,
    mode_of,
    store_lines,
    store_record,
)
from thirdviewbench.workers import PACKAGE, GroupedModel

EXPECTED = PACKAGE / "tests" / "data" / "score" / "score.yaml"

# The two models on the tests' one group, and the three judges.
MODEL_A = grouped("model-a")
MODEL_B = grouped("model-b")
JUDGES = tuple(grouped(f"judge-{number}") for number in (1, 2, 3))

# The tier file every run selected from, by the sha256 of its bytes, its seed, and the three trajectories by their sessions, the key every record names one by.
TIER_SHA256 = "3" * 64
SEED = 7
SESSIONS = tuple(
    (stem * 6)[:64] for stem in ("a1b2c3d4e5f6", "b2c3d4e5f6a7", "c3d4e5f6a7b8")
)
TRAJECTORIES = SESSIONS

# The one query of every trajectory and its one fact, which every facts vote names by hash.
QUERY = "Now the tests folder."
FACT = "the tests folder holds twelve files"
FACT_HASH = text_hash(FACT)

# The sha256 of the nudge file every plan names and every key covers, hand-written: no generation here took the nudge.
NUDGE_SHA256 = "6e" * 32

# The profiles by name: the rule's line one and the resolved profile's hash, as a run and a vote carry them.
PROFILES = {
    "example/named": ("The reader has alpha.", "a1" * 32),
    "example/rules": ("one item per line, no prose", "b2" * 32),
}

# What every vote carries of the question set's file and the render settings.
QUESTIONS_SHA256 = "7a" * 32
PROMPTS_SHA256 = "7b" * 32
SETTINGS_HASH = "d6" * 32

# The sampling every call went out under, and the rate policy.
SAMPLING = Sampling(temperature=0.0, max_output_tokens=None)

# The reasoning effort every composed run names: none, so the requests of these runs sent no reasoning_effort.
REASONING: Reasoning = "none"
RATE = RatePolicy(
    parallel=4,
    parallel_cap=16,
    retries=5,
    timeout_seconds=None,
    backoff_seconds=0.5,
    backoff_cap_seconds=8.0,
)

# The facts questions of the production set, every one asked per fact.
FACT_QUESTIONS = ("present", "placed", "reachable")

# The measured distance of an M cell, which bins to the 128k point past the edge at the geometric mean of 32k and 128k.
MEASURED_OFF = 80_000

# One letter per cell, a trajectory per row and the six points left to right.
#   W win: skim passes under every judge, facts pass.
#   O over-compressed: skim passes, facts fail on one question.
#   T wall of text: skim fails under every judge, facts pass.
#   F both fail.
#   E even split: one judge for the sample, one for the baseline, the third's orders disagree and drop.
#   D dropped order: two judges for the sample, the third's orders disagree and drop; a pass of two.
#   I tie: two judges call it a tie, the third the sample; the tie's majority fails.
#   N no answer: the generation failed, no vote.
#   B blank reply: no vote.
#   M measured off its aimed distance, 80k at 32k, a win binned to the 128k point.
#   V the two forms of the probability line differ: the placed question at 0.6, 0.6, 0.1 is yes per judge and no on the average; a win under the first form.
Letter = Literal["W", "O", "T", "F", "E", "D", "I", "N", "B", "M", "V"]
Outcome = Literal["sample", "baseline", "tie"]


class Run(NamedTuple):
    """One run folder: its setting, its profile, and per model the letters."""

    setting: Setting
    profile: str
    outcomes: dict[GroupedModel, tuple[str, str, str]]

    @property
    def folder(self) -> str:
        """The folder's name under RUNS: the setting and the profile's stem."""

        return f"{self.setting}-{self.profile.split('/')[1]}"


RUNS_COMPOSED = (
    Run(
        "agentic",
        "example/named",
        {
            MODEL_A: ("WVWWWW", "WWEOFW", "WDITNB"),
            MODEL_B: ("WWWWWF", "WWWTWF", "WWFOFF"),
        },
    ),
    Run(
        "agentic",
        "example/rules",
        {
            MODEL_A: ("WWWWWF", "WWWWWF", "WWMWWF"),
            MODEL_B: ("WWWWWF", "WWWWWF", "WWWWWF"),
        },
    ),
    Run("chat", "example/named", {MODEL_A: ("WWWWFF", "WWWFFF", "WWFFFF")}),
)

# Per letter, each judge's winner outcome with the sample as reply A, then as reply B.
SAMPLE: tuple[Outcome, Outcome] = ("sample", "sample")
BASELINE: tuple[Outcome, Outcome] = ("baseline", "baseline")
SKIM: dict[str, tuple[tuple[Outcome, Outcome], ...]] = {
    "W": (SAMPLE, SAMPLE, SAMPLE),
    "V": (SAMPLE, SAMPLE, SAMPLE),
    "O": (SAMPLE, SAMPLE, SAMPLE),
    "M": (SAMPLE, SAMPLE, SAMPLE),
    "T": (BASELINE, BASELINE, BASELINE),
    "F": (BASELINE, BASELINE, BASELINE),
    "E": (SAMPLE, BASELINE, ("sample", "baseline")),
    "D": (SAMPLE, SAMPLE, ("baseline", "sample")),
    "I": (("tie", "tie"), ("tie", "tie"), SAMPLE),
}
NO_VOTE = frozenset("NB")

# The probabilities of yes a facts question takes: every judge sure of a pass; under a fail the placed question's three are no under either form; under V two judges lean yes and one is sure of no, yes per judge and no on the average.
PASSING = (0.9, 0.9, 0.9)
FAILING = (0.1, 0.3, 0.9)
DIVERGENT = (0.6, 0.6, 0.1)
PLACED_BY_LETTER = {"O": FAILING, "F": FAILING, "V": DIVERGENT}

# A winner vote's probabilities: the class chosen and the two others.
CHOSEN = 0.8
OTHER = 0.1


@dataclass(frozen=True)
class Variant:
    """How a composed set departs from the default: a query of its own per trajectory, and reply texts shared across the trajectories at one distance, so two cells' votes tell apart by their query alone.

    Attributes:
        queries: per trajectory its query text; QUERY where a trajectory is not named.
        shared_replies: whether the replies' text leaves the trajectory out, one text per model and distance.
    """

    queries: Mapping[str, str] = field(default_factory=dict)
    shared_replies: bool = False

    def query_of(self, trajectory: str) -> str:
        """The trajectory's query text."""

        return self.queries.get(trajectory, QUERY)


# Codex's case: every trajectory its own query over one reply text per distance, so a vote is its cell's by the query alone.
TWO_QUERIES = Variant(
    {TRAJECTORIES[1]: "Now the docs folder.", TRAJECTORIES[2]: "Now the src folder."},
    True,
)


class Composed(NamedTuple):
    """One cell as composed: its line in cells.jsonl, the trajectory, the point aimed at, the letter, the query's text, and the sample's and the baseline's text, None for no reply."""

    line: int
    trajectory: str
    aimed: int
    letter: str
    query: str
    sample: str | None
    baseline: str | None


def letters_of(run: Run, model: GroupedModel) -> Iterator[tuple[int, str, int, str]]:
    """Every cell of the model under the run: its line in cells.jsonl, the trajectory, the point and the letter, in cells.jsonl's order."""

    rows = run.outcomes[model]
    line = 0
    for trajectory, row in zip(TRAJECTORIES, rows, strict=True):
        for aimed, letter in zip(DISTANCE_POINTS, row, strict=True):
            line += 1
            yield line, trajectory, aimed, letter


def measured_of(letter: str, aimed: int) -> int:
    """The distance the context measured: the aimed one, or MEASURED_OFF under M."""

    if letter == "M":
        return MEASURED_OFF

    return aimed


def messages_of(
    rule: str | None, trajectory: str, aimed: int, query: str
) -> list[Sent]:
    """A context's messages: the rule as the system message when there is one, the session's one turn, and the query last, as the runner sends it."""

    turns = [
        SentUser(role="user", content=f"{trajectory}: the session at {aimed} tokens"),
        SentUser(role="user", content=query),
    ]
    if rule is None:
        return turns

    return [SentSystem(role="system", content=rule), *turns]


def context_of(
    rule: str | None, trajectory: str, aimed: int, measured: int, query: str
) -> Context:
    """The context record of one cell, with the rule or without."""

    cell = PlainCell(kind="plain", messages=messages_of(rule, trajectory, aimed, query))

    return Context(
        hash=context_hash(cell, form="tool"),
        tool_turns="tool",
        cell=cell,
        tokens=measured + 12,
        measured=measured,
        haystack_tokens=0,
        haystack=[],
        trimmed=False,
        rule_hash=None if rule is None else text_hash(rule),
    )


def replies_of(
    model: GroupedModel, trajectory: str, aimed: int, letter: str, shared: bool
) -> tuple[str | None, str | None]:
    """The sample's and the baseline's text under the letter: both there, the sample a failure under N, blank under B; the trajectory left out of both when the texts are shared."""

    where = f"at {aimed}" if shared else f"on {trajectory} at {aimed}"
    baseline = f"{model.id} {where} without the rule: the list in prose"
    if letter == "N":
        return None, baseline

    if letter == "B":
        return "   ", baseline

    return f"{model.id} {where}: the list, one per line", baseline


def generation_of(
    model: GroupedModel,
    context: Context,
    position: Position,
    rule: RuleSet | None,
    reply: str | None,
) -> Generation:
    """One generation: the reply with the API's facts, or a status failure when there is none."""

    failed = reply is None

    return Generation(
        key=generation_key(
            context.hash,
            model,
            SAMPLING,
            CODE,
            REASONING,
            NUDGE_SHA256,
            mode=mode_of(context),
        ),
        context=context.hash,
        endpoint=model.endpoint,
        model=model.id,
        code=CODE,
        sampling=SAMPLING,
        mode="replay",
        tool_turns="tool",
        reasoning=REASONING,
        rule=rule,
        positions=[position],
        reply=reply,
        nudge=None,
        usage=None
        if failed
        else TokenUsage(input_tokens=context.tokens, output_tokens=9),
        model_version=None if failed else f"{model.id}-2026-01",
        calls=1,
        attempts=1,
        failure=StatusFailure(kind="status", status=500) if failed else None,
    )


def choice_of(outcome: Outcome, sample_side: str) -> str:
    """The class a judge chose under one order: the sample's side, the other side, or the tie."""

    if outcome == "tie":
        return "tie"

    other = "B" if sample_side == "A" else "A"

    return sample_side if outcome == "sample" else other


def vote_fields(
    judge: GroupedModel, profile: str, modality: Modality
) -> dict[str, object]:
    """What every vote of a judge carries under the profile and modality."""

    return {
        "judge": judge.id,
        "endpoint": judge.endpoint,
        "model": f"{judge.id}-stand-in",
        "profile": profile,
        "profile_hash": PROFILES[profile][1],
        "modality": modality,
        "settings_hash": SETTINGS_HASH if modality == "image" else None,
        "questions_sha256": QUESTIONS_SHA256,
        "prompts_sha256": PROMPTS_SHA256,
    }


def winner_vote(
    fields: dict[str, object],
    pair: tuple[str, str],
    side: str,
    outcome: Outcome,
    query: str = QUERY,
) -> Vote:
    """A winner vote over the pair's hashes in the order shown, the sample on `side`, under the query."""

    choice = choice_of(outcome, side)
    probabilities = {
        name: CHOSEN if name == choice else OTHER for name in ("A", "B", "tie")
    }

    return Vote.model_validate(
        {
            **fields,
            "asked": {
                "grader": "skim",
                "name": "winner",
                "replies": list(pair),
                "sample": side,
                "query": text_hash(query),
                "full_pages": [False, False],
            },
            "offered": ["A", "B", "tie"],
            "answer": {
                "type": "choice",
                "choice": choice,
                "probabilities": probabilities,
                "confidence": None,
            },
        }
    )


def facts_vote(
    fields: dict[str, object],
    reply: str,
    name: str,
    probability: float,
    query: str = QUERY,
) -> Vote:
    """A facts vote on the one fact of the reply, under the question `name` and the query."""

    return Vote.model_validate(
        {
            **fields,
            "asked": {
                "grader": "facts",
                "name": name,
                "fact": 0,
                "fact_hash": text_hash(FACT),
                "reply": reply,
                "query": text_hash(query),
                "full_page": False,
            },
            "offered": None,
            "answer": {
                "type": "predicate",
                "probability": probability,
                "confidence": None,
            },
        }
    )


def votes_of(cell: Composed, profile: str, modality: Modality) -> Iterator[Vote]:
    """Every vote on one cell under the modality, judge by judge: the winner under both orders, then the three facts questions, each naming the cell's query; none for a cell with no reply."""

    if cell.sample is None or cell.baseline is None or cell.letter in NO_VOTE:
        return

    sample, baseline = text_hash(cell.sample), text_hash(cell.baseline)
    for place, judge in enumerate(JUDGES):
        fields = vote_fields(judge, profile, modality)
        as_a, as_b = SKIM[cell.letter][place]
        yield winner_vote(fields, (sample, baseline), "A", as_a, cell.query)
        yield winner_vote(fields, (baseline, sample), "B", as_b, cell.query)
        for name in FACT_QUESTIONS:
            placed = PLACED_BY_LETTER.get(cell.letter, PASSING)
            probability = (placed if name == "placed" else PASSING)[place]
            yield facts_vote(fields, sample, name, probability, cell.query)


def plan_of(run: Run, contexts: list[Context]) -> RunPlan:
    """The run's plan over its models and the contexts assembled."""

    rule, rule_hash = PROFILES[run.profile]
    models = list(run.outcomes)
    units = len(contexts) * len(models)

    return RunPlan(
        harness="replay",
        tier=Given("tests/data/run/store/data/tier"),
        tier_sha256=TIER_SHA256,
        seed=SEED,
        tokenizer="o200k_base",
        stored_truncation=REFERENCE,
        tool_output_truncation=REFERENCE,
        setting=run.setting,
        selection=ByCount(kind="count", trajectories=len(TRAJECTORIES)),
        trajectories=list(TRAJECTORIES),
        queries=len(TRAJECTORIES),
        rule=RuleSet(name=run.profile, hash=rule_hash),
        rule_hashes={"short": text_hash(rule)},
        nudge_sha256=NUDGE_SHA256,
        directions=["against"],
        forms=["short"],
        placements=["system"],
        distances=list(DISTANCE_POINTS),
        models=[str(model) for model in models],
        endpoints=[GROUP],
        sampling=SAMPLING,
        rate=RATE,
        tool_turns="tool",
        reasoning=REASONING,
        code=CODE,
        cells=len(contexts) // 2,
        contexts=len(contexts) // 2,
        baselines=len(contexts) // 2,
        stored=0,
        calls=Calls(
            generations=units // 2,
            baselines=units // 2,
            nudge_allowance=units,
            total=2 * units,
        ),
        input_tokens=sum(context.tokens for context in contexts) * len(models),
        max_calls=1000,
    )


def trajectories_of(run: Run) -> Trajectories:
    """What the run selected: the three trajectories, each its own session and no haystack."""

    source = "example-agent" if run.setting == "agentic" else "example-chat"

    return Trajectories(
        tier_sha256=TIER_SHA256,
        seed=SEED,
        setting=run.setting,
        selection=ByCount(kind="count", trajectories=len(TRAJECTORIES)),
        trajectories=[
            SelectedTrajectory(
                session=f"{source}/{session}",
                tokens=96,
                queries=1,
                haystack=[],
            )
            for session in SESSIONS
        ],
    )


def cells_of(run: Run, variant: Variant) -> list[tuple[Composed, Context, Context]]:
    """Every cell of the run with its rule context and its baseline context, for the first model's letters: the contexts are the cells', whatever the model; a later model's letters change its replies alone."""

    rule, _ = PROFILES[run.profile]
    first = next(iter(run.outcomes))
    found = []
    for line, trajectory, aimed, letter in letters_of(run, first):
        measured = measured_of(letter, aimed)
        query = variant.query_of(trajectory)
        with_rule = context_of(rule, trajectory, aimed, measured, query)
        without = context_of(None, trajectory, aimed, measured, query)
        cell = Composed(line, trajectory, aimed, letter, query, None, None)
        found.append((cell, with_rule, without))

    return found


def composed_cells(run: Run, model: GroupedModel, variant: Variant) -> list[Composed]:
    """Every cell of the model under the run with its query and its replies, in cells.jsonl's order."""

    return [
        Composed(
            line,
            trajectory,
            aimed,
            letter,
            variant.query_of(trajectory),
            *replies_of(model, trajectory, aimed, letter, variant.shared_replies),
        )
        for line, trajectory, aimed, letter in letters_of(run, model)
    ]


def write_run(
    folder: Path, run: Run, modalities: tuple[Modality, ...], variant: Variant
) -> None:
    """One run folder: the plan, the trajectories, the cells, the contexts, every model's generations, and the votes under each modality."""

    rule, rule_hash = PROFILES[run.profile]
    cells = cells_of(run, variant)
    contexts = [
        context for _, with_rule, without in cells for context in (with_rule, without)
    ]
    store_record(folder / PLAN_FILE, plan_of(run, contexts))
    store_record(folder / TRAJECTORIES_FILE, trajectories_of(run))
    rows = []
    for cell, with_rule, without in cells:
        position = RulePosition(
            kind="rule",
            session_sha256=cell.trajectory,
            query=1,
            placement="system",
            distance=cell.aimed,
            direction="against",
            form="short",
        )
        rows.append(
            Cell(
                position=position,
                rule=run.profile,
                rule_hash=text_hash(rule),
                context=with_rule.hash,
                baseline=without.hash,
            )
        )
    store_lines(folder / CELLS_FILE, rows)
    for context in contexts:
        store_record(folder / CONTEXTS_FOLDER / f"{context.hash}.json", context)

    votes: list[Vote] = []
    for model in run.outcomes:
        for composed, (cell, with_rule, without) in zip(
            composed_cells(run, model, variant), cells, strict=True
        ):
            baseline_position = BaselinePosition(
                kind="baseline",
                session_sha256=cell.trajectory,
                query=1,
                family="start",
                distance=cell.aimed,
            )
            rule_set = RuleSet(name=run.profile, hash=rule_hash)
            sample = generation_of(
                model,
                with_rule,
                rows[cell.line - 1].position,
                rule_set,
                composed.sample,
            )
            baseline = generation_of(
                model, without, baseline_position, None, composed.baseline
            )
            store_record(generation_path(folder, sample.key), sample)
            store_record(generation_path(folder, baseline.key), baseline)
            for modality in modalities:
                votes.extend(votes_of(composed, run.profile, modality))
    store_lines(folder / VOTES_FILE, votes)


def compose(
    root: Path,
    modalities: tuple[Modality, ...] = ("image",),
    variant: Variant | None = None,
) -> list[Path]:
    """The three run folders under `root`, in RUNS_COMPOSED's order, the votes under the modalities given, the set as the variant has it, the default set with None."""

    chosen = Variant() if variant is None else variant
    folders = []
    for run in RUNS_COMPOSED:
        folder = root / run.folder
        write_run(folder, run, modalities, chosen)
        folders.append(folder)

    return folders

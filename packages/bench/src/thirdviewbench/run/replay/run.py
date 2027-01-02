"""The generation stage end to end: the run's options, the plan over the tier, the rule and the axes, and the run that generates every unit not yet stored and writes the records under --out.

The plan assembles every context before the first call, so a tier or a profile that refuses does
so before anything is spent, and the cap is read against the calls the plan counts. A harness
placement's contexts come last, through the harness worker in one run over every cell and
baseline the walk asked for, one per model, since the harness's request follows the model string.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import assert_never

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import Hash, Reasoning, Truncation
from thirdviewbench.contracts.run import (
    FAMILY_OF,
    HARNESS_PLACEMENTS,
    BaselinePosition,
    Calls,
    Cell,
    Context,
    Direction,
    Family,
    Form,
    HarnessCell,
    ModelCounts,
    Placement,
    PlainCell,
    Position,
    RatePolicy,
    RulePosition,
    RuleSet,
    RunCounts,
    RunPlan,
    Sampling,
    SelectedTrajectory,
    Selection,
    Setting,
    TokenUsage,
    ToolTurns,
    Trajectories,
)
from thirdviewbench.contracts.store import Query
from thirdviewbench.data.build.text.boilerplate import Seen, stripped_messages
from thirdviewbench.data.build.text.truncation import (
    BudgetError,
    TruncationFlags,
    truncated_messages,
    truncation_of,
)
from thirdviewbench.data.store import SESSIONS_TABLE
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_file_at
from thirdviewbench.run.replay.contexts import (
    Body,
    RenderedTurn,
    TokenMeasure,
    baseline_of,
    body_of,
    measure_of,
    placed,
    rendered,
    tokens_of,
)
from thirdviewbench.run.replay.generate import (
    Made,
    Pending,
    Setup,
    calling_of,
    generated,
)
from thirdviewbench.run.replay.harness import (
    HarnessAsk,
    baseline_position,
    derived,
    form_refusal,
    harness_of,
    unlaid,
)
from thirdviewbench.run.replay.prompts import Prompts
from thirdviewbench.run.replay.rule import Rule, read_rule, rule_hash
from thirdviewbench.run.replay.store import (
    CELLS_FILE,
    CONTEXTS_FOLDER,
    COUNTS_FILE,
    MODE,
    PLAN_FILE,
    TRAJECTORIES_FILE,
    generation_key,
    generation_path,
    mode_of,
    store_lines,
    store_record,
    stored_generation,
)
from thirdviewbench.run.replay.tier import (
    Pointer,
    Tier,
    haystack_of,
    read_tier,
    selected,
)
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import Endpoints, GroupedModel, refuse_ungrouped

# The placements the full form goes on: the whole block as the system message alone, line one everywhere else.
FULL_FORM_PLACEMENTS: frozenset[Placement] = frozenset({"system"})

# How a plan over a stored --out is refused when it differs in anything but the narrowable fields or names a cell the store lacks or holds otherwise.
ANOTHER_PLAN = "--out: another plan is a new --out"

# The plan's fields a rerun over the same --out may change: the positions and what counts them, which may
# narrow, and the figures that touch no record: the cap, the rate and the tier's spelling. Everything else,
# the tier file's hash, the setting, the rule, the nudge file, the models, the sampling, the tool turns, the effort and the code, is the plan.
NARROWABLE = frozenset(
    {
        "tier",
        "selection",
        "trajectories",
        "queries",
        "rule_hashes",
        "directions",
        "forms",
        "placements",
        "distances",
        "rate",
        "cells",
        "contexts",
        "baselines",
        "stored",
        "calls",
        "input_tokens",
        "max_calls",
    }
)

# How the full form alone is refused where no system placement is named: the run would plan no cell.
FULL_FORM_ALONE = (
    "--form: full goes on the system placement alone, and no system placement is named"
)


def model_repeated(models: Sequence[GroupedModel]) -> tuple[int, int] | None:
    """The positions, counted from one, of a model named again and of its first naming, None when every model is named once."""

    for later, model in enumerate(models, 1):
        earlier = models.index(model) + 1
        if earlier != later:
            return later, earlier

    return None


@dataclass(frozen=True)
class Options:
    """One run's options, every flag of the command as the library takes it.

    Attributes:
        tier: the tier as given and resolved.
        profiles: the profile files, one resolved as profile check resolves it, several joined into one set.
        setting: the setting whose trajectories the run covers.
        selection: how many trajectories, or which split.
        directions: the rule directions named.
        forms: the rule forms named.
        placements: the placements named.
        distances: the distances named.
        models: the models, each on its group.
        endpoints: the endpoint groups by name.
        sampling: the sampling settings.
        rate: the rate policy.
        max_calls: the cap on the calls the plan may count.
        out: where the records go.
        code: the code the run runs under.
        tool_turns: how the recorded tool turns go out.
        reasoning: the reasoning effort every model runs under, none to send no reasoning_effort.
        truncation: the three --tool-output flags as given, the tier's drafted cut standing where none was.
        nudge: the nudge file as the shared loader read it, the shipped one or --nudge's: the one sentence a reply that is a tool call is answered with.
    """

    tier: GivenFolder
    profiles: tuple[Path, ...]
    setting: Setting
    selection: Selection
    directions: tuple[Direction, ...]
    forms: tuple[Form, ...]
    placements: tuple[Placement, ...]
    distances: tuple[int, ...]
    models: tuple[GroupedModel, ...]
    endpoints: Endpoints
    sampling: Sampling
    rate: RatePolicy
    max_calls: int
    out: Path
    code: RunCode
    tool_turns: ToolTurns
    reasoning: Reasoning
    truncation: TruncationFlags
    nudge: Prompts

    def __post_init__(self) -> None:
        """Refuse a model on no group named, a model named twice, the parser's rules said once more where options are built in code, and a code no run writes.

        Raises:
            RunError: a model named again, by the two positions.
        """

        refuse_ungrouped(self.endpoints, self.models)
        repeated = model_repeated(self.models)
        if repeated is not None:
            later, earlier = repeated
            raise RunError(f"--model: model {later} names model {earlier} again")


@dataclass(frozen=True)
class Planned:
    """What the plan found: the plan record, the trajectories selected, the cells by position, every context by hash, and per model the units left to generate and the count found stored."""

    plan: RunPlan
    trajectories: Trajectories
    cells: list[Cell]
    contexts: dict[Hash, Context]
    work: dict[GroupedModel, list[Pending]]
    skipped: dict[GroupedModel, int]


@dataclass(frozen=True)
class Loaded:
    """What the plan reads before any context is assembled: the tier, the measure of its tokenizer, the cut the contexts' tool outputs are under, and the rule.

    Attributes:
        tier: the tier read whole.
        measure: the tier's tokenizer as a measure.
        truncation: the tool-output truncation the contexts are under, the tier's drafted cut, what the drafter saw, or the flags' tighter one.
        rule: the rule read from the profiles.
    """

    tier: Tier
    measure: TokenMeasure
    truncation: Truncation
    rule: Rule


# How an ask of the harness worker is keyed: its position's canonical JSON and the model as given, so a baseline is asked once per query, distance and model.
type AskKey = tuple[str, str]


@dataclass(frozen=True)
class Walked:
    """One trajectory as the walk carries it to every query: its pointer, and the model its own session records, read once where a harness placement needs it and None otherwise.

    Attributes:
        pointer: the trajectory.
        recorded_model: the model its own session records, None where its source records none or no harness placement is named.
    """

    pointer: Pointer
    recorded_model: str | None


@dataclass
class Assembly:
    """The cells and contexts gathered while the plan walks the grid, with each context's positions, and the harness cells left to derive once the walk is done."""

    cells: list[Cell]
    contexts: dict[Hash, Context]
    positions: dict[Hash, dict[str, Position]]
    asks: dict[AskKey, HarnessAsk] = field(default_factory=dict)

    def add(self, context: Context, position: Position) -> None:
        """Keep a context by its hash and a position it serves, once."""

        self.contexts.setdefault(context.hash, context)
        self.positions.setdefault(context.hash, {})[position.model_dump_json()] = (
            position
        )

    def ask(self, ask: HarnessAsk) -> None:
        """Keep an ask of the harness worker, once per position and model."""

        self.asks.setdefault(key_of(ask.position, ask.model), ask)


def key_of(position: Position, model: GroupedModel) -> AskKey:
    """An ask's key: its position's canonical JSON and the model as given."""

    return position.model_dump_json(), str(model)


def forms_on(placement: Placement, forms: Sequence[Form]) -> list[Form]:
    """The forms a placement takes: every one named on the system placement, the short form alone elsewhere."""

    if placement in FULL_FORM_PLACEMENTS:
        return list(forms)

    return [form for form in forms if form == "short"]


def baselines_of(
    pointer: Pointer,
    body: Body,
    query: str,
    families: set[Family],
    measure: TokenMeasure,
    form: ToolTurns,
) -> dict[Family, Context]:
    """The baseline context per family wanted.

    Raises:
        RunError: a family's baseline cannot be assembled over the body, said by the trajectory's place.
    """

    found: dict[Family, Context] = {}
    for family in sorted(families):
        try:
            found[family] = baseline_of(body, family, query, measure, form)
        except RunError as refused:
            refuse(RunError(f"{pointer.place()}: {refused}"))

    return found


def harness_asks(
    assembly: Assembly,
    options: Options,
    rule: Rule,
    walked: Walked,
    body: Body,
    ordinal: int,
    query: str,
    placement: Placement,
) -> None:
    """The asks of one harness placement at one query and distance: per model the baseline with no file laid, once, and per direction a rule cell in the short form."""

    pointer = walked.pointer
    for model in options.models:
        harness = harness_of(model.id)
        baseline = BaselinePosition(
            kind="baseline",
            session_sha256=pointer.id,
            query=ordinal,
            family="harness",
            distance=body.distance,
        )
        assembly.ask(
            HarnessAsk(
                baseline,
                model,
                harness,
                body,
                query,
                "",
                None,
                pointer,
                walked.recorded_model,
            )
        )
        for direction in options.directions:
            for form in forms_on(placement, options.forms):
                position = RulePosition(
                    kind="rule",
                    session_sha256=pointer.id,
                    query=ordinal,
                    placement=placement,
                    distance=body.distance,
                    direction=direction,
                    form=form,
                )
                assembly.ask(
                    HarnessAsk(
                        position,
                        model,
                        harness,
                        body,
                        query,
                        rule.texts[form],
                        placement,
                        pointer,
                        walked.recorded_model,
                    )
                )


def assemble_query(
    assembly: Assembly,
    *,
    options: Options,
    loaded: Loaded,
    walked: Walked,
    body: Body,
    ordinal: int,
    query: Query,
) -> None:
    """Every cell of one query at one distance: per placement, direction and form the context with the rule, and per family the baseline beside it; a harness placement's cells are asked of the worker and made once the walk is done."""

    rule, measure, pointer = loaded.rule, loaded.measure, walked.pointer
    plain = [
        placement
        for placement in options.placements
        if placement not in HARNESS_PLACEMENTS
    ]
    families = {FAMILY_OF[placement] for placement in plain}
    baselines = baselines_of(
        pointer, body, query.prompt, families, measure, options.tool_turns
    )
    for placement in options.placements:
        if placement in HARNESS_PLACEMENTS:
            harness_asks(
                assembly, options, rule, walked, body, ordinal, query.prompt, placement
            )
            continue

        baseline = baselines[FAMILY_OF[placement]]
        assembly.add(
            baseline,
            BaselinePosition(
                kind="baseline",
                session_sha256=pointer.id,
                query=ordinal,
                family=FAMILY_OF[placement],
                distance=body.distance,
            ),
        )
        for direction in options.directions:
            for form in forms_on(placement, options.forms):
                try:
                    context = placed(
                        body,
                        placement,
                        rule.texts[form],
                        query.prompt,
                        measure,
                        options.tool_turns,
                    )
                except RunError as refused:
                    refuse(RunError(f"{pointer.place()}: {refused}"))

                position = RulePosition(
                    kind="rule",
                    session_sha256=pointer.id,
                    query=ordinal,
                    placement=placement,
                    distance=body.distance,
                    direction=direction,
                    form=form,
                )
                assembly.add(context, position)
                assembly.cells.append(
                    Cell(
                        position=position,
                        rule=rule.name,
                        rule_hash=rule_hash(rule.texts[form]),
                        context=context.hash,
                        baseline=baseline.hash,
                    )
                )


def turns_of(
    loaded: Loaded, pointer: Pointer, ref: str, owner: str
) -> list[RenderedTurn]:
    """The session `ref` names as the trajectory's context carries it: its row's messages through the boilerplate strip, then under the run's truncation, then rendered under the measure with `owner` in its ids.

    A cut kept from a roomier configuration is cut again; the strip's count goes nowhere.

    Raises:
        RunError: the row outside its record or none at its coordinates, said by the source's position and the store's words; or a second cut's dropped count passes the contract's bound, said by the trajectory's place and the kind.
        OSError: the row's file cannot be read.
    """

    seen = stripped_messages(loaded.tier.messages(ref))
    try:
        messages = truncated_messages(
            seen.turns, loaded.truncation, loaded.measure.name
        )
    except RefusalError as error:
        refuse(RunError(f"{pointer.place()}: {stored_detail(error)}"))

    return rendered(Seen(messages, seen.lines), loaded.measure, owner)


def recorded_model_of(loaded: Loaded, pointer: Pointer) -> str | None:
    """The model the trajectory's own session records, which a harness trajectory names as its agent's; None where the source records none, or where no harness placement needs it.

    Raises:
        RunError: the row outside its record or none at its coordinates, said by the source's position and the store's words.
    """

    ref = pointer.session
    row = loaded.tier.fetched(ref, loaded.tier.index[ref], SESSIONS_TABLE)

    return row.session_model


def assemble(
    assembly: Assembly, options: Options, loaded: Loaded, pointer: Pointer
) -> SelectedTrajectory:
    """Every cell of one trajectory over the distances and its queries, and the trajectory as the run records it."""

    session = turns_of(loaded, pointer, pointer.session, pointer.id)
    episodes = haystack_of(loaded.tier, pointer)
    recorded_model = None
    if HARNESS_PLACEMENTS & set(options.placements):
        recorded_model = recorded_model_of(loaded, pointer)
    walked = Walked(pointer, recorded_model)

    def load(ref: str) -> list[RenderedTurn]:
        return turns_of(loaded, pointer, ref, ref.split("/", 1)[1])

    for distance in options.distances:
        body = body_of(
            pointer.place(), session, episodes, distance, loaded.measure, load
        )
        for ordinal, query in enumerate(pointer.task.queries, 1):
            assemble_query(
                assembly,
                options=options,
                loaded=loaded,
                walked=walked,
                body=body,
                ordinal=ordinal,
                query=query,
            )

    return SelectedTrajectory(
        session=pointer.session,
        tokens=tokens_of(session),
        queries=len(pointer.task.queries),
        haystack=episodes,
    )


def under_model(context: Context, model: GroupedModel) -> bool:
    """Whether the context is generated under the model: every plain context is, a harness context under the model it was derived for alone; a cell of any other kind is unreachable by the contract and refused here."""

    cell = context.cell
    match cell:
        case PlainCell():
            return True
        case HarnessCell():
            return cell.model == str(model)
        case _:
            assert_never(cell)


def work_of(
    options: Options, assembly: Assembly
) -> tuple[dict[GroupedModel, list[Pending]], dict[GroupedModel, int]]:
    """Per model, the units whose generation is not stored under --out with a reply, a failed nudge's unit carrying its stored first reply so the nudge alone is rerun, and how many were found stored; a harness context counts under its own model alone."""

    work: dict[GroupedModel, list[Pending]] = {}
    skipped: dict[GroupedModel, int] = {}
    for model in options.models:
        units: list[Pending] = []
        found = 0
        for digest, context in assembly.contexts.items():
            if not under_model(context, model):
                continue

            key = generation_key(
                digest,
                model,
                options.sampling,
                options.code,
                options.reasoning,
                options.nudge.sha256,
                mode=mode_of(context),
            )
            stored = stored_generation(options.out, key)
            if stored is not None and stored.failure is None:
                found += 1
                continue

            positions = list(assembly.positions[digest].values())
            if stored is None:
                units.append(Pending(context, positions, key))
            else:
                units.append(
                    Pending(
                        context,
                        positions,
                        key,
                        stored.nudge,
                        stored.calls,
                        stored.attempts,
                    )
                )

        work[model] = units
        skipped[model] = found

    return work, skipped


def plan_of(
    options: Options,
    loaded: Loaded,
    trajectories: Trajectories,
    assembly: Assembly,
    work: dict[GroupedModel, list[Pending]],
    skipped: dict[GroupedModel, int],
) -> RunPlan:
    """The plan record over what was assembled and what is left to generate."""

    units = [unit for units in work.values() for unit in units]
    generations = sum(1 for unit in units if unit.context.rule_hash is not None)
    baselines = len(units) - generations
    with_rule = sum(
        1 for context in assembly.contexts.values() if context.rule_hash is not None
    )

    return RunPlan(
        harness=MODE,
        tier=options.tier.given,
        tier_sha256=loaded.tier.tier_sha256,
        seed=loaded.tier.declared.seed,
        tokenizer=loaded.measure.name,
        stored_truncation=loaded.tier.declared.tool_output_truncation,
        tool_output_truncation=loaded.truncation,
        setting=options.setting,
        selection=options.selection,
        trajectories=[
            trajectory.session_sha256 for trajectory in trajectories.trajectories
        ],
        queries=sum(trajectory.queries for trajectory in trajectories.trajectories),
        rule=RuleSet(name=loaded.rule.name, hash=loaded.rule.hash),
        rule_hashes={
            form: rule_hash(loaded.rule.texts[form]) for form in options.forms
        },
        nudge_sha256=options.nudge.sha256,
        directions=list(options.directions),
        forms=list(options.forms),
        placements=list(options.placements),
        distances=list(options.distances),
        models=[str(model) for model in options.models],
        endpoints=list(options.endpoints),
        sampling=options.sampling,
        rate=options.rate,
        tool_turns=options.tool_turns,
        reasoning=options.reasoning,
        code=options.code,
        cells=len(assembly.cells),
        contexts=with_rule,
        baselines=len(assembly.contexts) - with_rule,
        stored=sum(skipped.values()),
        calls=Calls(
            generations=generations,
            baselines=baselines,
            nudge_allowance=len(units),
            total=2 * len(units),
        ),
        input_tokens=sum(unit.context.tokens for unit in units),
        max_calls=options.max_calls,
    )


def harness_cells(assembly: Assembly, options: Options, loaded: Loaded) -> None:
    """The harness cells the walk asked for, derived through the worker in one run and kept: each answer a context under its position, and each rule cell a line with its own model's baseline beside it.

    Raises:
        RunError: the worker refused a cell, a check failed, or the worker died past the retries, said by the ask.
        StaleGeneratedError: generated/ is behind the contracts.
        OSError: a file cannot be written.
    """

    asks = list(assembly.asks.values())
    if not asks:
        return

    contexts = derived(asks, loaded.measure, options.rate, options.tool_turns)
    by_key = dict(zip(assembly.asks, contexts, strict=True))
    for ask, context in zip(asks, contexts, strict=True):
        assembly.add(context, ask.position)
        if ask.position.kind != "rule":
            continue

        baseline = by_key[key_of(baseline_position(ask.position), ask.model)]
        assembly.cells.append(
            Cell(
                position=ask.position,
                rule=loaded.rule.name,
                rule_hash=rule_hash(ask.rule),
                context=context.hash,
                baseline=baseline.hash,
            )
        )


def planned(options: Options) -> Planned:
    """Everything before the first call: the tier and the rule read, the trajectories selected, every cell assembled and hashed, the store read for what is done, and the plan.

    Raises:
        RunError: the full form alone with no system placement, a harness placement no harness of the models lays
            or one under the user tool-turn form, the tool-output flags against the tier's drafted cut, or the tier, tier.yaml, a pointer, a session, the
            profile, a cell or the harness worker refusing, said by place.
        StaleGeneratedError: a harness placement is named and generated/ is behind the contracts.
        OSError: a file cannot be read or written.
    """

    if "short" not in options.forms and not FULL_FORM_PLACEMENTS & set(
        options.placements
    ):
        raise RunError(FULL_FORM_ALONE)

    not_laid = unlaid(options.placements, options.models)
    if not_laid is not None:
        raise RunError(not_laid)

    not_sent = form_refusal(options.placements, options.tool_turns)
    if not_sent is not None:
        raise RunError(not_sent)

    tier = read_tier(options.tier.path)
    measure = measure_of(tier.declared.tokenizer)
    try:
        truncation = truncation_of(options.truncation, tier.declared.drafted_truncation)
    except BudgetError as error:
        refuse(RunError(f"{error}"))
    rule = read_rule(options.profiles)
    loaded = Loaded(tier, measure, truncation, rule)
    pointers = selected(tier, options.setting, options.selection)

    assembly = Assembly([], {}, {})
    chosen = [assemble(assembly, options, loaded, pointer) for pointer in pointers]
    harness_cells(assembly, options, loaded)
    trajectories = Trajectories(
        tier_sha256=tier.tier_sha256,
        seed=tier.declared.seed,
        setting=options.setting,
        selection=options.selection,
        trajectories=chosen,
    )
    work, skipped = work_of(options, assembly)
    plan = plan_of(options, loaded, trajectories, assembly, work, skipped)

    return Planned(plan, trajectories, assembly.cells, assembly.contexts, work, skipped)


def counts_of(model: GroupedModel, made: list[Made], skipped: int) -> ModelCounts:
    """What this run did under one model: the units it stored, with this run's own calls, attempts and usage."""

    return ModelCounts(
        endpoint=model.endpoint,
        model=model.id,
        generated=len(made),
        skipped=skipped,
        failed=sum(1 for one in made if one.generation.failure is not None),
        nudged=sum(1 for one in made if one.generation.nudge is not None),
        calls=sum(one.calls for one in made),
        attempts=sum(one.attempts for one in made),
        usage=TokenUsage(
            input_tokens=sum(
                one.usage.input_tokens for one in made if one.usage is not None
            ),
            output_tokens=sum(
                one.usage.output_tokens for one in made if one.usage is not None
            ),
        ),
    )


def stored_cells(out: Path) -> set[str] | None:
    """The cells cells.jsonl under --out holds, each as its canonical JSON, None when no run wrote one yet.

    Raises:
        RunError: a stored line outside the contract, by the file and the line.
    """

    path = out / CELLS_FILE
    if not is_file_at(path):
        return None

    cells = set()
    for number, line in every_line_of(path.read_bytes()):
        try:
            cell = validated(loaded_json(line), Cell)
        except JsonLineError as error:
            refuse(RunError(f"{CELLS_FILE}:{number}: {error}"))
        except RefusalError as error:
            refuse(RunError(f"{CELLS_FILE}:{number}: {stored_detail(error)}"))

        cells.add(cell.model_dump_json())

    return cells


def stored_plan(out: Path) -> RunPlan | None:
    """The plan plan.json under --out holds, None when no run wrote one yet.

    Raises:
        RunError: a stored plan outside the contract, by the file.
    """

    path = out / PLAN_FILE
    if not is_file_at(path):
        return None

    try:
        return validated(loaded_json(path.read_bytes()), RunPlan)
    except JsonLineError as error:
        refuse(RunError(f"{PLAN_FILE}: {error}"))
    except RefusalError as error:
        refuse(RunError(f"{PLAN_FILE}: {stored_detail(error)}"))


def fixed_of(plan: RunPlan) -> dict[str, object]:
    """What a plan fixes for its --out: every field but the narrowable ones."""

    return plan.model_dump(mode="json", exclude=set(NARROWABLE))


def same_or_narrower(out: Path, work: Planned) -> bool:
    """Whether the plan may run over what --out holds: nothing stored yet, or the stored plan the same in everything but the narrowable fields and every cell of this plan among the stored ones, position and hashes alike.

    A cell the store lacks would land on a generation whose positions name it not; a plan that sends the
    tool turns in the other form, places another rule, samples otherwise or nudges in other words would store
    generations under new keys beside the old and leave cells.jsonl and plan.json saying what the store does
    not hold.

    Raises:
        RunError: a stored plan or cells file outside the contract.
    """

    cells = stored_cells(out)
    if cells is None:
        return True

    plan = stored_plan(out)
    if plan is None or fixed_of(plan) != fixed_of(work.plan):
        return False

    return {cell.model_dump_json() for cell in work.cells} <= cells


def run(options: Options, work: Planned) -> RunCounts:
    """The run over a plan.

    The plan, the trajectories, the cells (when none is stored) and the contexts written first, then per
    model every unit generated through the group and stored by key as the model's calls end, and the counts
    last; no log of the client's lands under --out.

    Raises:
        RunError: another plan over --out, the stored one differing in anything but the narrowable fields or a cell the store lacks or holds otherwise; a stored plan or cells file outside the contract.
        OSError: a record cannot be written.
    """

    out = options.out
    if not same_or_narrower(out, work):
        raise RunError(ANOTHER_PLAN)

    store_record(out / PLAN_FILE, work.plan)
    store_record(out / TRAJECTORIES_FILE, work.trajectories)
    if not is_file_at(out / CELLS_FILE):
        store_lines(out / CELLS_FILE, work.cells)
    for digest, context in work.contexts.items():
        store_record(out / CONTEXTS_FOLDER / f"{digest}.json", context)

    models = []
    for model, units in work.work.items():
        setup = Setup(
            model,
            options.endpoints[model.endpoint],
            options.sampling,
            options.rate,
            options.code,
            options.tool_turns,
            work.plan.rule,
            options.reasoning,
            options.nudge,
        )
        made = generated(units, setup, calling_of(options.rate))
        for one in made:
            store_record(generation_path(out, one.generation.key), one.generation)
        models.append(counts_of(model, made, work.skipped[model]))

    counts = RunCounts(plan=work.plan, models=models)
    store_record(out / COUNTS_FILE, counts)

    return counts

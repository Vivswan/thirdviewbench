"""A run folder as the scoring reads it: the runner's plan, cells, contexts and generations through its own readers, and the graders' votes.jsonl beside them, joined to the system placement's short-form cells by the replies' hashes.

Every refusal names the run as --runs gave it, a file by name, a line by number, a judge by its
place among --judges, a modality, and a kind; never a path under the run, a reply, or a stored
value. A vote about a reply outside the scored cells, another placement's or the full form's, and
a vote on a question no pass line reads, skim's other two and the checklist's, are left unread.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given, RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import is_blank
from thirdviewbench.contracts.run import (
    Cell,
    Context,
    Form,
    Harness,
    Placement,
    RunPlan,
)
from thirdviewbench.contracts.votes import (
    CheckQuestion,
    FactQuestion,
    Modality,
    SkimQuestion,
    Vote,
)
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.run import VOTES_FILE
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_file_at
from thirdviewbench.run.replay.harness import query_of
from thirdviewbench.run.replay.run import stored_plan
from thirdviewbench.run.replay.store import (
    CELLS_FILE,
    CONTEXTS_FOLDER,
    GENERATIONS_FOLDER,
    PLAN_FILE,
    generation_key,
    mode_of,
    stored_generation,
)
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.score.pass_lines import (
    WINNER,
    FactKey,
    Outcome,
    outcome_of,
    probability_of,
)
from thirdviewbench.score.util import ScoreError, UnreadAnswerError
from thirdviewbench.workers import GroupedModel

# The cells the score reads: the rule on the system placement, in its short form.
SCORED_PLACEMENT: Placement = "system"
SCORED_FORM: Form = "short"

# A winner vote's identity in the index: the modality, the judge, the query's hash, the two replies' hashes in the order shown, and the side the sample held.
type WinnerKey = tuple[Modality, GroupedModel, str, str, str, str]

# A reply's facts votes in the index: the modality, the judge, the query's hash and the reply's hash.
type FactsKey = tuple[Modality, GroupedModel, str, str]


@dataclass(frozen=True)
class Panel:
    """What the scoring run names, which every vote read is held to: the judges as NAME:model in --judges' order, and the modalities.

    Attributes:
        judges: the judges, each its endpoint group's name and its id.
        modalities: the modalities scored, each a block of the output.
    """

    judges: tuple[GroupedModel, ...]
    modalities: tuple[Modality, ...]


@dataclass(frozen=True)
class Judged:
    """One cell of one model under one modality as the pass lines take it.

    Attributes:
        line: the cell's line in cells.jsonl, its place in every refusal.
        cell: the cell.
        measured: the tokens the stored context measured between the rule and the query.
        answered: whether the sample and the baseline both replied, not blank; False carries no vote.
        skim: per judge in the panel's order, what the winner vote said with the sample as reply A, then as reply B.
        facts: per judge in the panel's order, the probability of yes per fact and question.
    """

    line: int
    cell: Cell
    measured: int
    answered: bool
    skim: tuple[tuple[Outcome, Outcome], ...]
    facts: tuple[dict[FactKey, float], ...]


@dataclass(frozen=True)
class RunFolder:
    """One run read whole: the folder as given, its plan, its models, and per model and modality the scored cells with their votes.

    Attributes:
        given: the folder as --runs gave it and resolved.
        plan: the run's plan.
        models: the run's models, in the plan's order.
        judged: per model and modality, the cells in cells.jsonl's order.
    """

    given: GivenFolder
    plan: RunPlan
    models: tuple[GroupedModel, ...]
    judged: dict[tuple[GroupedModel, Modality], list[Judged]]

    def scored_trajectories(self) -> list[str]:
        """The plan's trajectories with a scored cell, in the plan's order: what the bootstrap resamples, the same for every model and modality of the run."""

        cells = next(iter(self.judged.values()), [])
        named = {cell.cell.position.session_sha256 for cell in cells}

        return [
            trajectory for trajectory in self.plan.trajectories if trajectory in named
        ]


@dataclass
class VoteIndex:
    """The votes a run's file holds that a pass line reads, by what they are about, each line kept so a question asked again is said by both lines.

    Attributes:
        winners: per winner key, what the vote said of the sample.
        facts: per facts key, the probability of yes per fact and question.
        lines: per key of either kind, the line that holds the vote.
    """

    winners: dict[WinnerKey, Outcome] = field(default_factory=dict)
    facts: dict[FactsKey, dict[FactKey, float]] = field(default_factory=dict)
    lines: dict[WinnerKey | tuple[FactsKey, FactKey], int] = field(default_factory=dict)


def placed(given: Given, detail: str) -> ScoreError:
    """A refusal of the run, the folder as --runs gave it before the detail: the text alone comes here, so no raise carries the resolved path."""

    return ScoreError(f"{given}: {detail}")


def read_plan(folder: GivenFolder) -> RunPlan:
    """The run's plan, through the runner's reader.

    Raises:
        ScoreError: no plan under the run, or one outside the contract.
        OSError: the file cannot be read.
    """

    try:
        plan = stored_plan(folder.path)
    except RunError as error:
        refuse(placed(folder.given, str(error)))

    if plan is None:
        raise placed(folder.given, f"{PLAN_FILE}: missing")

    return plan


def grouped(named: str) -> GroupedModel:
    """A model as the plan names it, NAME:model, as the key reads it."""

    endpoint, _, model = named.partition(":")

    return GroupedModel(endpoint, model)


def scored_cells(folder: GivenFolder) -> list[tuple[int, Cell]]:
    """The cells of cells.jsonl the score reads, each with its line.

    Raises:
        ScoreError: no cells file, a line outside the contract, or no cell on the scored placement and form.
        OSError: the file cannot be read.
    """

    path = folder.path / CELLS_FILE
    if not is_file_at(path):
        raise placed(folder.given, f"{CELLS_FILE}: missing")

    found = []
    for number, line in every_line_of(path.read_bytes()):
        try:
            cell = validated(loaded_json(line), Cell)
        except JsonLineError as error:
            refuse(placed(folder.given, f"{CELLS_FILE}:{number}: {error}"))
        except RefusalError as error:
            detail = stored_detail(error)
            refuse(placed(folder.given, f"{CELLS_FILE}:{number}: {detail}"))

        position = cell.position
        if position.placement == SCORED_PLACEMENT and position.form == SCORED_FORM:
            found.append((number, cell))

    if not found:
        raise placed(
            folder.given,
            f"{CELLS_FILE}: no cell on the {SCORED_PLACEMENT} placement in the {SCORED_FORM} form",
        )

    return found


def context_of(folder: GivenFolder, digest: str) -> tuple[int, str, Harness]:
    """What the context stored under `digest` says of its cell: the tokens measured between the rule and the query, the hash of the query, the last message as sent, which every vote on the cell names, and the mode its generations are keyed under.

    Raises:
        ScoreError: no context under the hash, or one outside the contract.
        OSError: the file cannot be read.
    """

    path = folder.path / CONTEXTS_FOLDER / f"{digest}.json"
    if not is_file_at(path):
        raise placed(folder.given, f"{CONTEXTS_FOLDER}/{digest}: missing")

    try:
        context = validated(loaded_json(path.read_bytes()), Context)
    except JsonLineError as error:
        refuse(placed(folder.given, f"{CONTEXTS_FOLDER}/{digest}: {error}"))
    except RefusalError as error:
        detail = stored_detail(error)
        refuse(placed(folder.given, f"{CONTEXTS_FOLDER}/{digest}: {detail}"))

    return context.measured, text_hash(query_of(context.cell)), mode_of(context)


def reply_of(
    folder: GivenFolder,
    plan: RunPlan,
    model: GroupedModel,
    digest: str,
    *,
    mode: Harness,
) -> str | None:
    """The reply the model made over the context stored under `digest`, keyed under `mode`, through the runner's reader; None for a failure or a blank reply, which answered nothing.

    Raises:
        ScoreError: no generation under the key, or one outside the contract.
        OSError: the file cannot be read.
    """

    key = generation_key(
        digest,
        model,
        plan.sampling,
        plan.code,
        plan.reasoning,
        plan.nudge_sha256,
        mode=mode,
    )
    try:
        generation = stored_generation(folder.path, key)
    except RunError as error:
        refuse(placed(folder.given, str(error)))

    if generation is None:
        raise placed(folder.given, f"{GENERATIONS_FOLDER}/{key}: missing")

    if generation.reply is None or is_blank(generation.reply):
        return None

    return generation.reply


def read_votes(folder: GivenFolder) -> Iterator[tuple[int, Vote]]:
    """Every line of votes.jsonl under the run as its vote, with its number, read strictly as the votes contract reads itself.

    Raises:
        ScoreError: no votes file, a line that is no JSON, or one outside the contract.
        OSError: the file cannot be read.
    """

    path = folder.path / VOTES_FILE
    if not is_file_at(path):
        raise placed(folder.given, f"{VOTES_FILE}: missing")

    for number, line in every_line_of(path.read_bytes()):
        try:
            yield number, validated(loaded_json(line), Vote, strict=True)
        except JsonLineError as error:
            refuse(placed(folder.given, f"{VOTES_FILE}:{number}: {error}"))
        except RefusalError as error:
            detail = stored_detail(error)
            refuse(placed(folder.given, f"{VOTES_FILE}:{number}: {detail}"))


def under_the_run(
    folder: GivenFolder,
    panel: Panel,
    plan: RunPlan,
    queries: set[str],
    number: int,
    vote: Vote,
) -> None:
    """Refuse a vote the scoring run does not name: under a modality or by a judge outside the panel, under another profile than the run's rule, or about a query no scored context ends with.

    Raises:
        ScoreError: any of the four, by the line and the field.
    """

    if vote.modality not in panel.modalities:
        raise placed(
            folder.given, f"{VOTES_FILE}:{number}: modality: not named by --modality"
        )

    if GroupedModel(vote.endpoint, vote.judge) not in panel.judges:
        raise placed(
            folder.given, f"{VOTES_FILE}:{number}: judge: not named by --judges"
        )

    if vote.profile_hash != plan.rule.hash:
        raise placed(
            folder.given, f"{VOTES_FILE}:{number}: profile_hash: not the run's rule"
        )

    asked = vote.asked
    if not isinstance(asked, CheckQuestion) and asked.query not in queries:
        raise placed(
            folder.given,
            f"{VOTES_FILE}:{number}: asked.query: names no query of the run",
        )


def kept_once(
    folder: GivenFolder,
    index: VoteIndex,
    key: WinnerKey | tuple[FactsKey, FactKey],
    number: int,
) -> None:
    """Keep the line a question's vote sits on, refusing the question asked again.

    Raises:
        ScoreError: a vote on the same question stands on an earlier line, both named.
    """

    earlier = index.lines.get(key)
    if earlier is not None:
        raise placed(
            folder.given,
            f"{VOTES_FILE}:{number}: asks the question of line {earlier} again",
        )

    index.lines[key] = number


def indexed(
    folder: GivenFolder, panel: Panel, plan: RunPlan, queries: set[str]
) -> VoteIndex:
    """The run's votes a pass line reads, indexed: the winner votes by query, pair and side, the facts votes by query and reply with each fact's hash in its key, every other vote left unread.

    Raises:
        ScoreError: a vote outside the run, a question asked again, or an answer a pass line cannot read, by the line.
        OSError: the file cannot be read.
    """

    index = VoteIndex()
    for number, vote in read_votes(folder):
        under_the_run(folder, panel, plan, queries, number, vote)
        judge = GroupedModel(vote.endpoint, vote.judge)
        asked = vote.asked
        try:
            if isinstance(asked, SkimQuestion) and asked.name == WINNER:
                first, second = asked.replies
                key = (vote.modality, judge, asked.query, first, second, asked.sample)
                kept_once(folder, index, key, number)
                index.winners[key] = outcome_of(vote)
            elif isinstance(asked, FactQuestion):
                on_reply = (vote.modality, judge, asked.query, asked.reply)
                fact = (asked.fact, asked.fact_hash, asked.name)
                kept_once(folder, index, (on_reply, fact), number)
                answers = index.facts.setdefault(on_reply, {})
                answers[fact] = probability_of(vote)
        except UnreadAnswerError as error:
            refuse(placed(folder.given, f"{VOTES_FILE}:{number}: answer: {error}"))

    return index


def judged_cell(
    folder: GivenFolder,
    panel: Panel,
    index: VoteIndex,
    modality: Modality,
    number: int,
    cell: Cell,
    replies: tuple[str, str] | None,
    context: tuple[int, str],
) -> Judged:
    """One cell with every judge's votes under the modality, or none when a reply answered nothing.

    Args:
        folder: the run.
        panel: the judges and modalities named.
        index: the run's votes.
        modality: the modality read.
        number: the cell's line in cells.jsonl.
        cell: the cell.
        replies: the sample's and the baseline's text, None when either answered nothing.
        context: the tokens the context measured, and the hash of the query it ends with.

    Raises:
        ScoreError: a judge with no winner vote under an order, no facts vote, or other facts questions than the first judge's, by the cell's line and the judge's place.
    """

    measured, query = context
    if replies is None:
        return Judged(number, cell, measured, False, (), ())

    sample, baseline = text_hash(replies[0]), text_hash(replies[1])
    skim: list[tuple[Outcome, Outcome]] = []
    facts: list[dict[FactKey, float]] = []
    for place, judge in enumerate(panel.judges, 1):
        who = f"{CELLS_FILE}:{number}: judge {place} of --judges"
        as_a = index.winners.get((modality, judge, query, sample, baseline, "A"))
        as_b = index.winners.get((modality, judge, query, baseline, sample, "B"))
        if as_a is None or as_b is None:
            side = "A" if as_a is None else "B"
            raise placed(
                folder.given,
                f"{who}: no {WINNER} vote with the sample as reply {side} under {modality}",
            )

        answers = index.facts.get((modality, judge, query, sample))
        if not answers:
            raise placed(folder.given, f"{who}: no facts vote under {modality}")

        if facts and set(answers) != set(facts[0]):
            raise placed(
                folder.given,
                f"{who}: other facts questions than judge 1's under {modality}",
            )

        skim.append((as_a, as_b))
        facts.append(answers)

    return Judged(number, cell, measured, True, tuple(skim), tuple(facts))


def read_run(folder: GivenFolder, panel: Panel) -> RunFolder:
    """The run under `folder` read whole: its plan, its scored cells, each cell's measured distance and query from its stored context, each model's replies over them, and the votes joined to the cells under every modality named.

    Raises:
        ScoreError: a file missing or outside its contract, a vote outside the run, or a cell a judge did not vote on, by place and kind.
        OSError: a file cannot be read.
    """

    plan = read_plan(folder)
    cells = scored_cells(folder)
    models = tuple(grouped(named) for named in plan.models)
    read = {number: context_of(folder, cell.context) for number, cell in cells}
    contexts = {
        number: (measured, query) for number, (measured, query, _) in read.items()
    }
    modes = {number: mode for number, (_, _, mode) in read.items()}
    queries = {query for _, query in contexts.values()}
    index = indexed(folder, panel, plan, queries)

    judged: dict[tuple[GroupedModel, Modality], list[Judged]] = {
        (model, modality): [] for model in models for modality in panel.modalities
    }
    for model in models:
        for number, cell in cells:
            sample = reply_of(folder, plan, model, cell.context, mode=modes[number])
            baseline = reply_of(folder, plan, model, cell.baseline, mode=modes[number])
            replies = None if sample is None or baseline is None else (sample, baseline)
            for modality in panel.modalities:
                judged[model, modality].append(
                    judged_cell(
                        folder,
                        panel,
                        index,
                        modality,
                        number,
                        cell,
                        replies,
                        contexts[number],
                    )
                )

    return RunFolder(folder, plan, models, judged)

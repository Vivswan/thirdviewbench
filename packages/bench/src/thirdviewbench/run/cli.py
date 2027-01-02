"""The run leaf: `thirdviewbench run --harness replay --tier DIR --profile FILE --setting S (--trajectories N | --split NAME) --direction D --form F --placement P... --distance N... --model NAME:ID... <groups> --max-calls N --out DIR`.

The flags beyond those: --reasoning EFFORT, --nudge FILE, --plan-only, the three --tool-output flags, the sampling and the rate policy. Its argument
types, its parser and its runner are registered by one line in the command tree.

The plan is printed before the first call and the cap read against it; `--plan-only` prints the plan
and exits 0 with no call made.
"""

import argparse
import sys
from pathlib import Path
from typing import get_args

from thirdviewbench.arguments import (
    TWO_GROUPS,
    Commands,
    ModelFlag,
    OnceFlag,
    add_endpoint_groups,
    at_least_one,
    count,
    file,
    given_existing_folder,
    grouped_model,
    output_folder,
    refusal,
    seconds,
    why,
    words_of,
)
from thirdviewbench.code import pinned_code
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import Reasoning, Split, Truncation
from thirdviewbench.contracts.run import (
    DIRECTIONS,
    FORMS,
    HARNESSES,
    PLACEMENTS,
    TOOL_TURNS,
    ByCount,
    BySplit,
    RatePolicy,
    ReplayPrompts,
    RunPlan,
    Sampling,
)
from thirdviewbench.data.build.text.truncation import TruncationFlags
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.retry import Retry
from thirdviewbench.run.replay.prompts import Prompts, shipped
from thirdviewbench.run.replay.run import (
    Options,
    Planned,
    model_repeated,
    planned,
    run,
)
from thirdviewbench.run.replay.store import MODE
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import StaleGeneratedError

# The rate policy's defaults, which reach the flags alone: the connections at the start, the most the ramp reaches, and the retry settings.
DEFAULT_PARALLEL = 4
DEFAULT_PARALLEL_CAP = 16
DEFAULT_RETRY = Retry(retries=5, backoff=0.5, cap=8.0)

# The sampling default: temperature 0 where the API allows it.
DEFAULT_TEMPERATURE = 0.0

# The reasoning effort every model runs under when --reasoning names none: no reasoning_effort sent, as before
# the flag; the draft's own default is medium, since its drafters are reasoning models.
DEFAULT_REASONING: Reasoning = "none"


# How a harness mode is refused: by kind, the word given left out.
HARNESS_WAITS = "is a harness mode, a live run, which no run makes; replay is the one mode that runs, its harness cells through --placement"


def harness(text: str) -> str:
    """The mode's word as given: replay goes on, a harness mode is refused by kind, and any other word is left to the closed set's refusal, so no word is printed."""

    if text != MODE and text in HARNESSES:
        raise argparse.ArgumentTypeError(HARNESS_WAITS)

    return text


def temperature(text: str) -> float:
    """A temperature from 0 to 2."""

    value = float(text)
    if not 0 <= value <= 2:
        raise argparse.ArgumentTypeError("not a temperature from 0 to 2")

    return value


def nudge_file(text: str) -> Prompts:
    """The nudge file at `text`, read here so --plan-only refuses a missing or malformed file too."""

    try:
        return read_set(Path(text), ReplayPrompts)
    except OSError as unread:
        refuse(refusal(why(unread)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def figures(truncation: Truncation) -> str:
    """A truncation's three figures as the plan says them: threshold/head/tail."""

    return f"{truncation.threshold}/{truncation.head}/{truncation.tail}"


def plan_lines(options: Options, work: Planned) -> list[str]:
    """The plan as the run says it on stderr before its first call: what it reads, the axes, the cells, the calls, the tokens by estimate and the cap, in figures, closed words and the arguments as given.

    The trajectories are counted, never named: the sessions' ids are the tier's own text, which
    plan.json keeps and no line carries.
    """

    plan: RunPlan = work.plan
    models = ", ".join(f"{model.endpoint}:{model.id}" for model in options.models)
    groups = ", ".join(options.endpoints)
    return [
        f"plan: tier {options.tier.given}, seed {plan.seed}, tokenizer {plan.tokenizer}, setting {plan.setting}",
        f"plan: {len(plan.trajectories)} trajectory(ies), {plan.queries} query(ies)",
        f"plan: rule from {plan.rule.name}, direction(s) {', '.join(plan.directions)}, form(s) {', '.join(plan.forms)}, tool turns {plan.tool_turns}",
        f"plan: placement(s) {', '.join(plan.placements)}; distance(s) {', '.join(str(d) for d in plan.distances)}",
        f"plan: model(s) {models} on group(s) {groups}, reasoning {plan.reasoning}",
        f"plan: {plan.cells} cell(s), {plan.contexts} context(s), {plan.baselines} baseline(s), {plan.stored} stored",
        f"plan: {plan.calls.total} call(s): {plan.calls.generations} generation(s), {plan.calls.baselines} baseline(s), {plan.calls.nudge_allowance} nudge allowance; {plan.input_tokens} input token(s) by estimate; cap {plan.max_calls}",
        f"plan: tool outputs stored cut at {figures(plan.stored_truncation)}, run under {figures(plan.tool_output_truncation)} (threshold/head/tail tokens)",
    ]


def default_reasoning(
    args: argparse.Namespace, _command: argparse.ArgumentParser
) -> None:
    """The check after the parse for --reasoning: a line that gave none runs at the default effort, so the namespace holds no value before the flag's one occurrence is read."""

    if not hasattr(args, "reasoning"):
        args.reasoning = DEFAULT_REASONING


def options_of(args: argparse.Namespace) -> Options:
    """The run's options from the parsed arguments, the code read once through the one reader, before anything else.

    A code the reader cannot pin, a clone with an uncommitted path under the code paths among them, is
    the command's usage error, exit 2, in the reader's words, as in every command.
    """

    selection: ByCount | BySplit
    if args.split is not None:
        selection = BySplit(kind="split", name=args.split)
    else:
        selection = ByCount(kind="count", trajectories=args.trajectories)

    return Options(
        tier=args.tier,
        profiles=tuple(args.profiles),
        setting=args.setting,
        selection=selection,
        directions=tuple(dict.fromkeys(args.directions)),
        forms=tuple(dict.fromkeys(args.forms)),
        placements=tuple(dict.fromkeys(args.placements)),
        distances=tuple(dict.fromkeys(args.distances)),
        models=tuple(args.models),
        endpoints=args.endpoints,
        sampling=Sampling(
            temperature=args.temperature, max_output_tokens=args.max_output_tokens
        ),
        rate=RatePolicy(
            parallel=args.parallel,
            parallel_cap=args.parallel_cap,
            retries=args.retries,
            timeout_seconds=args.timeout,
            backoff_seconds=args.backoff,
            backoff_cap_seconds=args.backoff_cap,
        ),
        max_calls=args.max_calls,
        out=args.out,
        code=pinned_code(args.command),
        tool_turns=args.tool_turns,
        reasoning=args.reasoning,
        truncation=TruncationFlags(
            args.tool_output_threshold, args.tool_output_head, args.tool_output_tail
        ),
        nudge=words_of("--nudge", args.nudge, shipped, args.command),
    )


def run_benchmark(args: argparse.Namespace) -> None:
    """Plan the run and print the plan, then under --plan-only exit 0 with no call, else refuse a plan over the cap, run, and print the counts as JSON.

    The one boundary over every input-failure kind: a flag's rule and the code pin's refusal are the
    command's usage error, exit 2; the plan's
    refusals of the tier, tier.yaml, a pointer, a session, the profile, the set's join, the tool-output
    flags against the tier's drafted cut or a cell, and
    the run's refusals of what --out holds, another plan or a stored file outside the contract, are one
    line, `run: <place>: <kind>`, exit 1; the cap is exit 2. The runner raises RunError alone past argparse,
    the profile library's refusals translated where the rule is read, so one class is caught here.
    """

    if args.parallel_cap < args.parallel:
        args.command.error(
            f"--parallel-cap {args.parallel_cap} is below --parallel {args.parallel}"
        )

    repeated = model_repeated(args.models)
    if repeated is not None:
        later, earlier = repeated
        args.command.error(f"--model: model {later} names model {earlier} again")

    try:
        options = options_of(args)
        work = planned(options)
        for line in plan_lines(options, work):
            print(line, file=sys.stderr)
        if args.plan_only:
            print(work.plan.model_dump_json(indent=2))
            return
        if work.plan.calls.total > options.max_calls:
            args.command.error(
                f"--max-calls: the plan counts {work.plan.calls.total} call(s), over the cap {options.max_calls}"
            )
        counts = run(options, work)
    except OSError as failure:
        raise SystemExit(f"run: {why(failure)}") from failure
    except (RunError, StaleGeneratedError) as refused:
        raise SystemExit(f"run: {refused}") from refused

    print(counts.model_dump_json(indent=2))


def add_run(commands: Commands) -> None:
    """The run command: the generation stage over a tier, every flag named, no model, endpoint, count or size by default."""

    parser = commands.add_parser(
        "run",
        help="the generation stage: a recorded trajectory as the context, the rule placed in it, one final reply per cell generated with the transcript's tools declared and none run, stored under --out by key",
    )
    parser.description = (
        "A run names everything: the tier, the profile, the setting, how many trajectories, "
        "the direction, the forms, the placements, the distances, the models on their endpoint groups, the reasoning "
        "effort, the cap "
        "on the calls and the output. The plan is printed before the first call; --plan-only stops there."
    )
    parser.add_argument(
        "--harness",
        type=harness,
        choices=list(HARNESSES),
        required=True,
        help=(
            "the mode: replay, the recorded transcript with one final reply generated and no live tool; "
            f"{', '.join(word for word in HARNESSES if word != MODE)}, the harness modes, a live run under the "
            "named harness, which no run makes; a harness cell comes under replay through --placement"
        ),
    )
    parser.add_argument(
        "--tier",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help="the data tier, store/data/<tier>: its sources, the sessions and trajectories under them, and its tier.yaml",
    )
    parser.add_argument(
        "--profile",
        dest="profiles",
        type=file,
        action="append",
        required=True,
        metavar="FILE",
        help=(
            "the reader's profile file, resolved over the base.yaml beside it as profile check resolves it; repeated, "
            "the files join into one set through the profile library, named by the members' names, a tier profile's "
            "reader/stem or a standalone file's stem, joined by a plus in the set's order, by each member's first condition"
        ),
    )
    parser.add_argument(
        "--setting",
        choices=["chat", "agentic"],
        required=True,
        help="the setting whose trajectories the run covers, by their sources' setting",
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--trajectories",
        type=at_least_one,
        metavar="N",
        help="how many trajectories of the setting the run covers, selected by the tier's seed",
    )
    which.add_argument(
        "--split",
        choices=list(get_args(Split)),
        help="a named split the tier defines, dev or test, in place of a count",
    )
    parser.add_argument(
        "--direction",
        dest="directions",
        choices=list(DIRECTIONS),
        action="append",
        required=True,
        help="how the rule stands to the session's prior format, recorded on every cell; repeatable",
    )
    parser.add_argument(
        "--form",
        dest="forms",
        choices=list(FORMS),
        action="append",
        required=True,
        help="the rule's form: short, its line one, on every placement; full, the whole block, on the system placement alone; repeatable",
    )
    parser.add_argument(
        "--placement",
        dest="placements",
        metavar="PLACEMENT",
        choices=list(PLACEMENTS),
        action="append",
        required=True,
        help=(
            "where the rule sits, one of system, first_user_turn, random_user_turn, every_user_turn (the system "
            "message, the first user turn, the user turn that begins the context to the distance with one whole "
            "episode before it, or every user turn, assembled here) or project_file, memory_index, memory_body, "
            "skill, every_turn_hook (a file the model's harness reads, derived through verbatim's harness worker "
            "per model: the project file, the memory index, the memory body, a skill, an every-turn hook); "
            "repeatable"
        ),
    )
    parser.add_argument(
        "--distance",
        dest="distances",
        type=count,
        action="append",
        required=True,
        metavar="N",
        help="the tokens between the rule and the query under the tier's tokenizer, 0 for the session alone with no haystack; repeatable",
    )
    parser.add_argument(
        "--model",
        dest="models",
        type=grouped_model,
        action=ModelFlag,
        nargs="+",
        required=True,
        metavar="NAME:ID",
        help="the models as NAME:model, each the endpoint group's name, a colon and the id it knows, one or more",
    )
    parser.add_argument(
        "--reasoning",
        choices=list(get_args(Reasoning.__value__)),
        action=OnceFlag,
        default=argparse.SUPPRESS,
        help=f"the reasoning effort every model runs under, or none to send no reasoning_effort, given once (default: {DEFAULT_REASONING})",
    )
    parser.after_parse.append(default_reasoning)
    add_endpoint_groups(
        parser,
        "URL/chat/completions, or URL/responses under --api responses",
        f"{TWO_GROUPS} --model fast:example-model slow:other-model",
        DEFAULT_RETRY,
        call="a call",
        on=(
            "408, 409, 429, 5xx, a connection error or a timeout; a call past them is stored as "
            "failed and rerun on resume"
        ),
        past_cap=(
            "is a budget hold: every call in flight waits it out once before its next request, "
            "then the held call goes again, charged to no retry"
        ),
    )
    parser.add_argument(
        "--tool-turns",
        choices=list(TOOL_TURNS),
        default="tool",
        help=(
            "how a recorded tool turn goes out: tool, with role tool and an id from its position, the "
            "assistant turn before it carrying the matching call rebuilt from the record's text, the "
            "transcript's tool names declared with tool_choice none (an endpoint refusing tool_choice is "
            "asked again without it, a tool call answered anyway gets the one nudge), an endpoint "
            "refusing the tool messages themselves recorded as the tool_form failure; or user, the "
            "output as a user message with the call in the assistant's text (default: tool)"
        ),
    )
    parser.add_argument(
        "--nudge",
        type=nudge_file,
        metavar="FILE",
        help=(
            "the nudge as a YAML file in the shape of prompts/replay.yaml: the one sentence sent after a "
            "reply that is a tool call; the plan and every nudge record name the file by its sha256, every "
            "generation's key covers it, and a run over a stored --out under another file is another plan "
            "(default: prompts/replay.yaml under the repository root)"
        ),
    )
    parser.add_argument(
        "--tool-output-threshold",
        type=at_least_one,
        metavar="TOKENS",
        help="the most tokens, under the tier's tokenizer, a stored tool output keeps whole in a context; one over it goes out as its head, its tail and the marker between them (default: the tier's drafted cut, what the drafter saw)",
    )
    parser.add_argument(
        "--tool-output-head",
        type=count,
        metavar="TOKENS",
        help="the most tokens of a cut tool output's start that go out; a stored cut keeping more is cut again to it, the tokens lost added to its dropped count (default: the tier's drafted cut, what the drafter saw)",
    )
    parser.add_argument(
        "--tool-output-tail",
        type=count,
        metavar="TOKENS",
        help=(
            "the most tokens of a cut tool output's end that go out, cut again the same way; with the head at most "
            "the threshold, and none of the three past the tier's drafted cut, which a run cannot restore "
            "(default: the tier's drafted cut, what the drafter saw)"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=temperature,
        default=DEFAULT_TEMPERATURE,
        help=f"the temperature sent on every call (default: {DEFAULT_TEMPERATURE:g})",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=at_least_one,
        metavar="N",
        help="the cap on a reply's tokens sent on every call (default: none, the API's own)",
    )
    parser.add_argument(
        "--max-calls",
        type=at_least_one,
        required=True,
        metavar="N",
        help="the cap on the calls the plan may count: the generations, the baselines and one nudge each; a plan over it is refused before any call",
    )
    parser.add_argument(
        "--out",
        type=output_folder,
        required=True,
        metavar="DIR",
        help="where plan.json, trajectories.json, cells.jsonl, contexts/, generations/ and counts.json go: outside the repository, or inside it where git ignores; a rerun skips every generation stored there under the same key",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="print the plan, as lines on stderr and as JSON on stdout, and exit 0 with no call made and nothing written",
    )
    parser.add_argument(
        "--parallel",
        type=at_least_one,
        default=DEFAULT_PARALLEL,
        metavar="N",
        help=f"the calls in flight at the start, grown toward --parallel-cap while no 429 arrives and cut when one does (default: {DEFAULT_PARALLEL})",
    )
    parser.add_argument(
        "--parallel-cap",
        type=at_least_one,
        default=DEFAULT_PARALLEL_CAP,
        metavar="N",
        help=f"the most calls in flight at once (default: {DEFAULT_PARALLEL_CAP})",
    )
    parser.add_argument(
        "--timeout",
        type=seconds,
        metavar="SECONDS",
        help="the time one attempt of a call may take; an attempt past it fails as a timeout, which the retries take up (default: none)",
    )
    parser.set_defaults(run=run_benchmark)

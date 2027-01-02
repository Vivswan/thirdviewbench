"""The score leaf of the command tree: `thirdviewbench score --runs DIR... --judges NAME:MODEL... [--modality NAME...] [--seed N] --tier public|private|personal --out DIR`, its argument types and its runner, registered by the shared command module.

No model is called: the votes are read as the graders stored them, and the key of no endpoint is
read. The judges and the modalities are named here, since no run record names them, and a vote
outside what is named is refused rather than dropped.
"""

import argparse
from pathlib import Path

from thirdviewbench.arguments import (
    Commands,
    GivenFolder,
    count,
    given_output_folder,
    grouped_model,
    probing,
    why,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import TIER_NAMES
from thirdviewbench.contracts.score import (
    ABSOLUTE_DISTANCES,
    DISTANCE_POINTS,
    SCORING_VERSION,
    TIE_BREAK_POINT,
)
from thirdviewbench.contracts.votes import MODALITIES
from thirdviewbench.profile.graders.run import InputError, Judges
from thirdviewbench.readers.unread import is_folder_at, is_link_at, is_there
from thirdviewbench.score.rank import (
    DEFAULT_SEED,
    SCORE_FILE,
    Settled,
    score_file,
    write_score,
)
from thirdviewbench.score.read import Panel, read_run
from thirdviewbench.score.util import ScoreError


def run_folder(text: str) -> GivenFolder:
    """A run folder as given, one that is there, and resolved: the check and the resolution inside the probing boundary, so a folder the system will not read is refused by the errno's words, never by a traceback naming the path."""

    path = Path(text)
    with probing():
        is_dir = is_folder_at(path)
        resolved = path.resolve()

    if not is_dir:
        raise argparse.ArgumentTypeError("not a folder")

    return GivenFolder(Given(text), resolved)


def score_place(out: GivenFolder) -> str:
    """score.yaml under --out as every line names it: by the folder's given spelling, never its resolved path."""

    return out.as_given(SCORE_FILE)


def run_score(args: argparse.Namespace) -> None:
    """Score the runs: every run read and held to the judges and modalities named, the scores, the headline and the buckets computed, score.yaml written under --out, and the count published on stdout.

    Exit 1 on a run the scoring refuses, by place and kind, 2 on a flag's rule or an output
    already there.
    """

    try:
        judges = Judges(tuple(args.judges))
    except InputError as error:
        args.command.error(f"--judges: {error}")

    taken = args.out.path / SCORE_FILE
    if is_link_at(taken) or is_there(taken):
        args.command.error(
            f"--out: {score_place(args.out)} is already there: a scoring run "
            "publishes once; another run is a new --out"
        )

    panel = Panel(judges.ids, tuple(dict.fromkeys(args.modalities)))
    settled = Settled(panel, args.seed, args.tier)
    try:
        runs = [read_run(folder, panel) for folder in args.runs]
        file = score_file(runs, settled)
        write_score(args.out, file)
    except ScoreError as refused:
        raise SystemExit(f"score: {refused}") from refused
    except OSError as failure:
        raise SystemExit(f"score: {why(failure)}") from failure

    print(f"{len(file.scores)} score(s) in {score_place(args.out)}")


def add_score(commands: Commands) -> None:
    """The score branch, registered by the shared command module."""

    distances = ", ".join(f"{point // 1000}k" for point in ABSOLUTE_DISTANCES)
    tie_break = f"{TIE_BREAK_POINT // 1000}k"
    parser = commands.add_parser(
        "score",
        help=(
            "one score per model and profile over the stored votes and the run records: the win "
            "rate over the distance points on the system placement with its bootstrap interval, "
            "the breakdown and the no-answer rate, the headline over the agentic setting with "
            "chat beside it, and the rank buckets, as score.yaml under --out"
        ),
    )
    parser.description = (
        f"Scoring version {SCORING_VERSION}. Each run folder is a run's --out with the graders' "
        "votes.jsonl beside its records, every judge's raw vote on its own line. The pass lines "
        "reduce a question across the judges named: a class by majority, an even split "
        "failing, a probability per judge at 0.5 or more then by the panel's majority, an "
        "even split failing; skim counts a judge only when both "
        "orders of the pair agree, a tie failing; facts takes every fact and question, all yes. "
        "The win rate is the share of cells whose sample beat the model's own no-rule reply, "
        f"averaged with equal weight over {len(DISTANCE_POINTS)} points, the session alone and the "
        f"distances {distances}; "
        "a cell counts under its aimed point, or where the record measured another distance, under "
        "the nearest distance in log distance, and at the session alone whatever the session's length. "
        "Models rank only within one mode, tier file, profile set and modality; models whose "
        f"intervals overlap share a bucket, ordered by score, then the {tie_break} point's win rate. "
        "Exit 0 once score.yaml is written, 1 on a run the scoring refuses, 2 on a flag's rule."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        type=run_folder,
        required=True,
        metavar="DIR",
        help=(
            "the run folders, each a run's --out holding plan.json, cells.jsonl, contexts/, "
            "generations/ and the graders' votes.jsonl; one tier file and mode across them, one run "
            "per setting and profile, the agentic runs over one set of models, named in every "
            "line as typed"
        ),
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        type=grouped_model,
        required=True,
        metavar="NAME:MODEL",
        help=(
            "the judges whose votes the pass lines reduce over, each as NAME:model as grade "
            "named them, each once; a vote by any other judge is refused, and a cell any named "
            "judge did not vote on is refused"
        ),
    )
    parser.add_argument(
        "--modality",
        dest="modalities",
        nargs="+",
        choices=MODALITIES,
        default=["image"],
        metavar="NAME",
        help=(
            "the modalities scored, image or text or both, each its own block of scores, "
            "headline and ranks; a vote under a modality not named is refused (default: image)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=count,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"the seed the bootstrap resamples the trajectories under, recorded in the file (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--tier",
        choices=TIER_NAMES,
        required=True,
        metavar="|".join(TIER_NAMES),
        help=(
            f"whose rows the file names, one of {', '.join(TIER_NAMES)}, the tier folder's own "
            "name as data/ names it, declared here and held to the run's tier by pack run: the "
            "file ranks every tier's rows but the personal tier's, which stand beside no other row"
        ),
    )
    parser.add_argument(
        "--out",
        type=given_output_folder,
        required=True,
        metavar="DIR",
        help=(
            "where score.yaml goes: outside the repository, or inside it where git ignores, "
            "holding no score.yaml yet"
        ),
    )
    parser.set_defaults(run=run_score)

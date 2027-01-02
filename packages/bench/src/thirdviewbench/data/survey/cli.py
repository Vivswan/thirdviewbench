"""The survey leaf of the command tree: `thirdviewbench survey <source> [--out DIR] [flags]`, its argument types, its defaults and its runner, registered by the shared command module."""

import argparse
import os
from collections.abc import Mapping
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from thirdviewbench.arguments import (
    CACHE_VARIABLE,
    Commands,
    add_retry_flags,
    at_least_one,
    count,
    file,
    given_folder,
    main_checkout,
    output_folder,
    refusal,
    token_of,
    variable_name,
    why,
)
from thirdviewbench.code import CodeError, pinned_code
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.survey.funnel import Funnel
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.contracts.survey.tiers import FileTiers
from thirdviewbench.data.audit.call.tokens import WORDS
from thirdviewbench.data.survey.passes.shortlist import (
    DEFAULT_HAYSTACK,
    DEFAULT_TRAJECTORIES,
)
from thirdviewbench.data.survey.refilter import refilter
from thirdviewbench.data.survey.rules.tiers import TierTable, read_table, shipped_tiers
from thirdviewbench.data.survey.run import (
    DEFAULT_HAND_CHECK,
    DEFAULT_REACH_TOKENS,
    DEFAULT_SEED,
    DEFAULT_TOKENIZER,
    DEFAULT_WORKERS,
    Options,
    survey,
)
from thirdviewbench.data.survey.sources.loader import (
    RegistryError,
    inside_public_tree,
    registries,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker.pool import StartError
from thirdviewbench.readers.json_text import dumps, json_value
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.retry import RETRY, Retry

# A survey's --out when none is given: under the work tier, which git ignores, one folder per source.
SURVEY_OUT_UNDER_MAIN = Path("work") / "survey"


def sources_dir(text: str) -> Path:
    """A --sources-dir as given, a folder the process may list outside the public tree, its registry read at the command and never here, so the flag's own refusals name the folder by position."""

    folder = Path(text)
    try:
        with os.scandir(folder):
            pass
    except FileNotFoundError, NotADirectoryError:
        refuse(argparse.ArgumentTypeError("no folder there"))
    except OSError as error:
        refuse(refusal(why(error)))

    if inside_public_tree(folder):
        raise argparse.ArgumentTypeError("inside the public tree")

    return folder


def tiers_file(text: str) -> TierTable:
    """The tier table of the file at `text`, read here so a dry run refuses a missing or malformed file too, by the file's name and the kind, never the path."""

    try:
        return read_table(Path(text), FileTiers)
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def cache_root(args: argparse.Namespace) -> Path | None:
    """The cache root a survey reads the hub through: --cache when given, else CACHE_VARIABLE from the environment, an empty value in either meaning no cache, and none under --refilter, which reads no hub and so has no root to validate."""

    if args.refilter:
        return None

    cache = given_folder(args.cache, "--cache", CACHE_VARIABLE, args.command)
    if cache is None:
        return None

    return cache.path


def hub_token(args: argparse.Namespace) -> str | None:
    """The bearer token a survey's hub requests carry: the value of the variable --hf-token-env names, None without the flag for an anonymous read, and None under --refilter, which makes no hub request and so reads no variable.

    A named variable that is unset or empty ends the command at the parser, exit 2, naming the flag
    and the variable, before any request. The value itself is handed on and never printed.
    """

    if args.refilter:
        return None

    return token_of(args.hf_token_env, "--hf-token-env", args.command)


def tier_table(args: argparse.Namespace) -> TierTable:
    """The tier table a survey ranks by: --tiers when given, else the file shipped beside the survey, read here so a broken shipped file ends the command at the parser too, exit 2, naming the flag."""

    if args.tiers is not None:
        return args.tiers

    try:
        return shipped_tiers()
    except FileRefusalError as error:
        args.command.error(f"--tiers: {error}")


def declared_counts(declared: Mapping[str, object]) -> dict[str, int]:
    """The declared part by kind and count, as the terminal shows it: the values themselves, a subset's name, a filter's values, a skip rule, a model's name, the companion's repository, stay in the saved funnel and reach no stream."""

    return {
        "subsets": len(declared.get("subsets") or ()),
        "field_filters": len(declared.get("field_filters") or {}),
        "skip_files": len(declared.get("skip_files") or ()),
        "model": int(declared.get("model") is not None),
        "companion": int(declared.get("companion") is not None),
    }


def funnel_lines(funnel: Funnel) -> str:
    """The funnel as the survey and the refilter print it: the saved record's own JSON with its declared part by kind and count, read off that JSON so a stand-in that writes the JSON alone prints the same way."""

    document = json_value(funnel.model_dump_json())
    declared = document.get("declared")
    if isinstance(declared, dict):
        document["declared"] = declared_counts(declared)

    return dumps(document, indent=2, ensure_ascii=False)


def run_survey(args: argparse.Namespace) -> None:
    """Survey args.source into args.out, or under --refilter rebuild its outputs from the summaries there, and print the funnel as JSON."""

    out = args.out
    if out is None:
        try:
            out = output_folder(
                str(main_checkout() / SURVEY_OUT_UNDER_MAIN / args.source)
            )
        except argparse.ArgumentTypeError as error:
            args.command.error(f"--out: {error}")

    code = pinned_code(args.command)
    try:
        known = registries(args.sources_dir)
    except (RegistryError, CodeError) as error:
        args.command.error(f"--sources-dir: {error}")

    if args.source not in known:
        args.command.error(
            "source: in neither the public registry nor a --sources-dir registry"
        )

    options = Options(
        source=known[args.source],
        sources_dirs=tuple(args.sources_dir),
        out=out,
        code=code,
        limit=args.limit,
        tokenizer=args.tokenizer,
        reach_tokens=args.reach_tokens,
        workers=args.workers,
        hand_check=args.hand_check,
        seed=args.seed,
        scrub_list=args.scrub_list,
        retry=Retry(retries=args.retries, backoff=args.backoff, cap=args.backoff_cap),
        cache=cache_root(args),
        hub_token=hub_token(args),
        shortlist=ShortlistCaps(
            trajectories=args.shortlist_trajectories, haystack=args.shortlist_haystack
        ),
        tiers=tier_table(args),
    )

    try:
        funnel = refilter(options) if args.refilter else survey(options)
    except OSError as unread:
        raise SystemExit(f"survey: {why(unread)}") from unread
    except RegistryError as error:
        args.command.error(f"--sources-dir: {error}")
    except (ValueError, BrokenProcessPool, StartError, CodeError) as error:
        raise SystemExit(f"survey: {error}") from error

    print(funnel_lines(funnel))


def add_survey(commands: Commands) -> None:
    """The survey branch: `thirdviewbench survey <source> [--out DIR] [flags]`."""

    parser = commands.add_parser(
        "survey",
        help="one run summary per run of a source, streamed from the hub at the commit the registry pins: the funnel, the lengths, the reach, a hand check sample, a shortlist for the build",
    )
    parser.add_argument(
        "source",
        metavar="source",
        help=(
            "the source to survey, by its name in the public registry, one of "
            f"{', '.join(sorted(SOURCES))}, or in a --sources-dir registry"
        ),
    )
    parser.add_argument(
        "--sources-dir",
        action="append",
        default=[],
        type=sources_dir,
        metavar="DIR",
        help=(
            "a sources tree in the public package's own shape, loaded by path: registry.py at its root binding NAME "
            "and SOURCES, and pillar folders of adapter modules importing the package's contracts and format "
            "readers. Repeatable; the public registry comes first, each directory after it in order, and a source, "
            "adapter module or registry name present twice is refused by the position of the second. Every "
            "record names the registry its source came from (default: the public registry alone)"
        ),
    )
    parser.add_argument(
        "--out",
        type=output_folder,
        help=(
            "where summaries.jsonl, lengths.json, reach.json, hand-check.jsonl, shortlist.json and, last, funnel.json "
            "go. The rule: outside any checkout, or inside one only where git ignores, since measured data must "
            f"never land where git would track it (default: {SURVEY_OUT_UNDER_MAIN}/<source> under the main "
            "checkout, which git ignores)"
        ),
    )
    parser.add_argument(
        "--cache",
        metavar="DIR",
        help=(
            "the folder whole hub files are kept under, hub/<kind>s/<repository>/<commit>/<path>, the commit the registry "
            "pins. Each file is "
            "fetched whole at its first open, under --limit too, and the planner and every worker read it from "
            "there, so a rerun fetches no file contents. The folder holds deletable copies alone, never an "
            f"output, under the same rule as --out. Unset, {CACHE_VARIABLE} from the environment names it. "
            "Empty, in either spelling, means no cache and the files streamed by range. The hub library's own "
            "cache, HF_HOME, belongs in a sibling folder, never under this root (default: no cache)"
        ),
    )
    parser.add_argument(
        "--hf-token-env",
        type=variable_name,
        metavar="VAR",
        help=(
            "the name of the environment variable holding the hub's bearer token, never the token itself: its "
            "value goes on every hub request and never on a command line, in a log or in an output. A named "
            "variable that is unset or empty stops the command before any request. Not read under --refilter, "
            "which makes no hub request. The hub library's own saved login is never consulted (default: none, "
            "an anonymous read)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=count,
        default=0,
        help=(
            "a cap on the rows read, from the first row group on, 0 for all. The parquet reader counts rows read, "
            "before an adapter's own selection of them, and the JSON Lines reader counts the rows its predicate "
            "keeps, since its planning pass counts them (default: 0)"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help=f"the reference tokenizer: a tiktoken encoding, or {WORDS} for whitespace words (default: {DEFAULT_TOKENIZER})",
    )
    parser.add_argument(
        "--reach-tokens",
        type=at_least_one,
        default=DEFAULT_REACH_TOKENS,
        help=f"the context length the reach check asks whole episodes to fill (default: {DEFAULT_REACH_TOKENS})",
    )
    parser.add_argument(
        "--workers",
        type=at_least_one,
        default=DEFAULT_WORKERS,
        help=f"row groups read at once, one process each; 1 reads in this process (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--hand-check",
        type=count,
        default=DEFAULT_HAND_CHECK,
        help=f"runs sampled into hand-check.jsonl with their turns, for the three judgment filters (default: {DEFAULT_HAND_CHECK})",
    )
    parser.add_argument(
        "--seed",
        type=count,
        default=DEFAULT_SEED,
        help=f"the seed the hand check samples under (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--shortlist-trajectories",
        type=count,
        default=DEFAULT_TRAJECTORIES,
        metavar="N",
        help=(
            "the most trajectory candidates shortlist.json lists: the pool's runs with no problem, tier by tier "
            "under the table of --tiers, spread over model family, repository, task kind, language and length "
            f"(default: {DEFAULT_TRAJECTORIES})"
        ),
    )
    parser.add_argument(
        "--shortlist-haystack",
        type=count,
        default=DEFAULT_HAYSTACK,
        metavar="N",
        help=(
            "the most haystack candidates shortlist.json lists: the whole runs with no problem of each agent "
            "model that are no trajectory candidate, the longest conversation first with the tool outputs left "
            f"out (default: {DEFAULT_HAYSTACK})"
        ),
    )
    parser.add_argument(
        "--tiers",
        type=tiers_file,
        metavar="FILE",
        help=(
            "the model tier table the deduplication slot and the shortlist rank by: a YAML file of family rows in "
            "precedence order, each a name, a tier (1 or 2), the token patterns found in the session model string "
            "in that order, and the patterns that take a model out of the family. The first row a model fits "
            "places it, every other model is tier 3, and the file replaces the shipped table whole. Under "
            "--refilter the folder is ranked by the file in place of the recorded table, funnel.json naming both "
            "and stderr the move; without --tiers the refilter is held to the shipped table recorded, by hash "
            "(default: the tiers.yaml shipped beside the survey)"
        ),
    )
    parser.add_argument(
        "--scrub-list",
        type=file,
        help="the replacement list: per line the text to replace, a tab, its replacement. Private, never in the repository (default: none)",
    )
    parser.add_argument(
        "--refilter",
        action="store_true",
        help=(
            "rebuild summaries.jsonl's filters, lengths.json, reach.json, the hand check's verdicts, shortlist.json "
            "and funnel.json from the summaries.jsonl already under --out, under the current rules, without the "
            "hub, the revision it recorded kept and the code the refilter's own: by the shipped table funnel.json "
            "recorded, held to the same bytes, or by the --tiers file given in place of the recorded table; a run "
            "that ranked by a --tiers file needs one"
        ),
    )
    add_retry_flags(
        parser,
        RETRY,
        call="a hub open or read",
        on="429, 408, 5xx or a transport failure, never a 401, 403 or 404",
        past_cap="is cut to the cap",
    )
    parser.set_defaults(run=run_survey)

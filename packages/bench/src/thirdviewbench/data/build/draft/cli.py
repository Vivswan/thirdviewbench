"""The root draft leaf: its parser and its runner, registered in the root branch.

`thirdviewbench root draft <input>... [--log-folder DIR | --log-list FILE] --log-format NAME --source NAME --out FILE --score P --similarity COSINE
--drafters NAME:ID... --scorers NAME:ID NAME:ID... --embedder NAME:ID <endpoint groups> [flags]`,
or in place of the logs and their format `--picks DIR --license FILE --max-calls N [--sources-dir DIR]...`, a survey's picks,
or `--queues FILE [--staging ROOT...] [<input>...]`, the per-bucket queues root queues wrote, the third door,
or
`--picks DIR --license FILE --sessions-only`, every pick a session line with no call and so no
model, group or cap. The endpoint groups, `--endpoint NAME --base-url URL --api-key-env VAR
[--headers-env VAR]`, repeat, and each model names its group as NAME:model, so the drafters,
the scorers and the
embedder may sit on different endpoints.
"""

import argparse
from pathlib import Path

from pydantic import ValidationError

from thirdviewbench.arguments import (
    CACHE_VARIABLE,
    NEEDLE_FILE,
    RUN_PAUSES,
    TWO_GROUPS,
    WORKER_FAILURES,
    Commands,
    GivenFile,
    GivenFolder,
    ModelFlag,
    OnceFlag,
    Parser,
    Resolved,
    add_endpoint_groups,
    add_log_format_flags,
    at_least_one,
    cosine,
    count,
    file,
    folder,
    given_folder,
    grouped_model,
    needle_file,
    needle_kinds,
    output_file,
    placed_at,
    probability,
    probing,
    refusal,
    refuse_tracked,
    token_of,
    variable_name,
    why,
    words_of,
)
from thirdviewbench.code import CodeError, pinned_code
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.draft import DraftPrompts
from thirdviewbench.contracts.refusal import Given, RefusalError, refuse, refused_record
from thirdviewbench.contracts.root import Truncation, is_blank
from thirdviewbench.data.audit.call.tokens import REFERENCE, WORDS
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.draft.candidates import candidates_file
from thirdviewbench.data.build.draft.input import PicksInput
from thirdviewbench.data.build.draft.options import (
    CANDIDATES_SUFFIX,
    DEFAULT_CANDIDATES,
    DEFAULT_FACTS,
    DEFAULT_QUERIES,
    DEFAULT_RAMP_START,
    DEFAULT_REASONING,
    DEFAULT_REDRAFT,
    DEFAULT_SEED,
    DEFAULT_WINDOW,
    DEFAULT_WORKERS,
    DROPPED_SUFFIX,
    NO_SOURCE_NAME,
    REPORT_SUFFIX,
    STAGING_FORMAT_UNDER_QUEUES,
    DoorError,
    FolderName,
    Options,
)
from thirdviewbench.data.build.draft.prompts import Prompts, shipped
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.data.build.draft.sidecar import sidecar_file
from thirdviewbench.data.build.draft.writer import (
    PART_PREFIX,
    PART_SUFFIX,
    beside_words,
    report_path,
)
from thirdviewbench.data.build.text import truncation
from thirdviewbench.data.build.text.truncation import (
    BudgetError,
    TruncationFlags,
    truncation_of,
)
from thirdviewbench.data.survey.cli import sources_dir
from thirdviewbench.data.survey.sources.loader import RegistryError, registries
from thirdviewbench.readers.needles import IDENTIFIER_KINDS, KINDS
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.readers.refused import (
    FileRefusalError,
    PlacedError,
    os_words,
    refused_detail,
)
from thirdviewbench.readers.unread import is_file_at, is_folder_at
from thirdviewbench.retry import RETRY, Retry
from thirdviewbench.workers import StaleGeneratedError, WorkerError


def source_name(text: str) -> FolderName:
    """--source: a source's folder name under sources/, parsed under the folder rule; the refusal names the role and the rule, never the text."""

    try:
        return FolderName(text, "--source")
    except ValueError:
        refuse(argparse.ArgumentTypeError(NO_SOURCE_NAME))


def named(text: str) -> str:
    """A tokenizer's name: anything but blank, which names nothing and would fail in a record later."""

    if is_blank(text):
        raise argparse.ArgumentTypeError("blank")

    return text


def records_file(text: str) -> GivenFile:
    """The --out.

    A file where git ignores, as output_file takes one, its report beside it where git ignores
    too, and its candidates file held to the same rule at its own destination; kept as given
    beside its resolved path, so a line names the file as the operator typed it.

    A report file is refused by the name given and by the file a link at that name reaches,
    the resolved form checked and never said: the refusal is the flag and fixed words. A part
    file's shape, a dot first or the part suffix last, is refused the same way, so no output is
    ever named like the part a write mints beside the records file. The report's own
    destination, a link at its name followed, is held to the records file's folder and to git's
    rule there, as the candidates file is; a folder or an unreadable file at it stays the run's
    read to say, by the OS kind. The dropped-sessions sidecar's suffix is refused as the part's
    is: every door writes a sidecar beside the records file, held to the folder and to git's
    rule as the candidates file is.
    """

    out = output_file(text)
    for suffix, what in (
        (REPORT_SUFFIX, "a report file"),
        (CANDIDATES_SUFFIX, "a candidates file"),
        (DROPPED_SUFFIX, "a dropped-sessions sidecar"),
    ):
        if Path(text).name.endswith(suffix) or out.name.endswith(suffix):
            raise argparse.ArgumentTypeError(
                f"names {what}, one that sits beside a records file"
            )
    for name in (Path(text).name, out.name):
        if name.startswith(PART_PREFIX) or name.endswith(PART_SUFFIX):
            raise argparse.ArgumentTypeError(
                "names a part file, the one a write mints beside a records file"
            )

    given = GivenFile(text, Resolved(out))
    try:
        with placed_at(beside_words(given)):
            report = report_path(out).resolve()
    except PlacedError as failure:
        refuse(argparse.ArgumentTypeError(f"{os_words(failure)}"))
    if report.parent != out.parent:
        raise argparse.ArgumentTypeError(
            f"{beside_words(given)}: a link out of the records file's folder"
        )

    refuse_tracked(out.parent, str(report))
    try:
        candidates_file(given)
        sidecar_file(given)
    except PlacedError as failure:
        refuse(argparse.ArgumentTypeError(f"{os_words(failure)}"))
    except FileRefusalError as refusal:
        refuse(argparse.ArgumentTypeError(f"{refusal}"))

    return given


def prompts_file(text: str) -> Prompts:
    """The prompts of the file at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return read_set(Path(text), DraftPrompts)
    except OSError as unread:
        refuse(refusal(why(unread)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def folder_here(text: str) -> GivenFolder:
    """A folder that is there, kept as given beside its path, so a line names what is under it by the folder's spelling and never a resolved path; a probe the system refuses is the errno's words."""

    path = Path(text)
    with probing():
        is_folder = is_folder_at(path)

    if not is_folder:
        raise argparse.ArgumentTypeError("not a folder")

    return GivenFolder(Given(text), path)


def file_here(text: str) -> GivenFile:
    """A file that is there, kept as given beside its resolved path, so a line names it as the operator typed it; a probe the system refuses is the errno's words."""

    path = Path(text)
    with probing():
        is_file = is_file_at(path)
        resolved = path.resolve()

    if not is_file:
        raise argparse.ArgumentTypeError("not a file")

    return GivenFile(text, Resolved(resolved))


def one_input(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    """The check after the parse for the input: a line naming neither --log-format, the logs' door, nor --picks, the survey's, is the command's usage error naming both, exit 2, before any run.

    argparse's one required group is a mutually exclusive one, and --log-format may stand
    beside --picks unread, so the rule across the two flags runs here, as every such rule does.
    """

    if args.log_format is None and args.picks is None and args.queues is None:
        command.error("one of the arguments --log-format --picks --queues is required")


def needle_default(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    """The check after the parse for the needle file: --needles as given, else the file NEEDLE_FILE names, so a run under the pointer gates without a flag."""

    args.needles = needle_file(args.needles, command)


def set_given(args: argparse.Namespace) -> bool:
    """Whether the line names any log by any of the set's three forms: a path named outright, --log-folder or --log-list."""

    return bool(args.input or args.log_folder or args.log_list)


def door_of(args: argparse.Namespace) -> PicksInput | None:
    """The input's door by the flags: the queues door's checks under --queues, else the picks input when the input is a survey's, None for the session logs."""

    if args.queues is not None:
        queues_input(args)
        return None

    return picks_of(args)


def queues_input(args: argparse.Namespace) -> None:
    """Refuse a queues line that mixes the doors or leaves a logs flag short: --picks beside --queues, a personal input without its format, or a picks flag; each a usage error naming the flag."""

    if args.picks is not None:
        args.command.error("--queues and --picks are two doors: one of them")
    if set_given(args) and args.log_format is None:
        args.command.error("--log-format is required with session logs")
    if args.log_format == "staging":
        args.command.error(STAGING_FORMAT_UNDER_QUEUES)
    if not set_given(args) and args.relay_patterns is not None:
        args.command.error("--relay-patterns needs session logs")
    for flag in ("--license", "--hf-token-env", "--picks-atif"):
        if getattr(args, flag[2:].replace("-", "_")) is not None:
            args.command.error(f"{flag} needs --picks")
    if args.sessions_only:
        args.command.error("--sessions-only needs --picks")
    if args.sources_dir:
        args.command.error("--sources-dir needs --picks")


def logs_input(args: argparse.Namespace) -> None:
    """Refuse a logs line, one under --log-format and no --picks, short of its logs or carrying a picks flag: each a usage error naming the flag."""

    if not set_given(args):
        args.command.error("an input is required: session logs, or --picks")
    if args.staging:
        args.command.error("--staging needs --queues")
    for flag in ("--license", "--hf-token-env", "--picks-atif"):
        if getattr(args, flag[2:].replace("-", "_")) is not None:
            args.command.error(f"{flag} needs --picks")
    if args.sessions_only:
        args.command.error("--sessions-only needs --picks")
    if args.sources_dir:
        args.command.error("--sources-dir needs --picks")


def no_call(args: argparse.Namespace) -> None:
    """Refuse a cap or a model beside --sessions-only, which makes no call: each a usage error naming the flag.

    A model comes with its group, which the parser holds to it before this, so the group is
    refused with the model; a group no model names is the parser's own refusal.
    """

    if args.max_calls is not None:
        args.command.error("--max-calls: --sessions-only makes no call")
    for flag in ("--drafters", "--scorers", "--pilot-scorers", "--embedder"):
        if getattr(args, flag[2:].replace("-", "_")):
            args.command.error(f"{flag}: --sessions-only makes no call")


def given_sources_dir(text: str) -> GivenFolder:
    """--sources-dir: the folder as the operator typed it beside the survey converter's path, so the report records the spelling given and the loader reads the path."""

    return GivenFolder(Given(text), sources_dir(text))


def picks_of(args: argparse.Namespace) -> PicksInput | None:
    """The picks input the flags name, None under the logs input: the input kind is --picks alone, never a path's shape, and each form that mixes the two or leaves either input short is a usage error naming the flag.

    The registry the shortlist's source is looked up in is the public one merged with each
    --sources-dir registry in order, through the survey's own loader, whose refusals by position
    and kind are the flag's.
    """

    if args.picks is None:
        logs_input(args)
        return None

    if args.staging:
        args.command.error("--staging needs --queues")
    if args.input:
        args.command.error("--picks takes no positional input")
    if args.relay_patterns is not None:
        args.command.error("--relay-patterns needs session logs")
    if args.license is None:
        args.command.error("--license is required under --picks")
    if args.sessions_only:
        no_call(args)
    elif args.max_calls is None:
        args.command.error("--max-calls is required under --picks")

    cache = given_folder(args.cache, "--cache", CACHE_VARIABLE, args.command)
    try:
        known = registries([folder.path for folder in args.sources_dir])
    except (RegistryError, CodeError) as error:
        args.command.error(f"--sources-dir: {error}")

    return PicksInput(
        folder=args.picks,
        license=args.license,
        cache=None if cache is None else cache.path,
        hub_token=token_of(args.hf_token_env, "--hf-token-env", args.command),
        sources=known,
        sources_dirs=tuple(str(folder.given) for folder in args.sources_dir),
        sessions_only=args.sessions_only,
        atif=args.picks_atif,
    )


def calling_flags(args: argparse.Namespace) -> None:
    """Refuse a run that calls short of its models: --drafters, --scorers and --embedder are optional to argparse for --sessions-only alone, which makes no call, so their absence is refused here outside it.

    The endpoint group is optional to argparse the same way, and a model named without its
    group is the parser's own pairing refusal, naming --endpoint, before this.
    """

    for flag in ("--drafters", "--scorers", "--embedder"):
        if not getattr(args, flag[2:]):
            args.command.error(
                f"{flag}: required to run; --sessions-only, which makes no call, takes none"
            )


def budget_of(args: argparse.Namespace) -> Truncation:
    """The cut the drafter's view is under, the tier's drafted cut; the record stays under the reference cut root build stores.

    The three --tool-output flags, each the reference cut's figure unless the line named
    another, held to the contract and to the reference cut on every side; a refusal is the
    flags' usage error.
    """

    flags = TruncationFlags(
        args.tool_output_threshold, args.tool_output_head, args.tool_output_tail
    )
    try:
        return truncation_of(flags, truncation.REFERENCE)
    except BudgetError as error:
        args.command.error(f"{error}")


def options_of(
    args: argparse.Namespace,
    picks: PicksInput | None,
    reading: Reading | None,
    code: RunCode,
    prompts: Prompts,
) -> Options:
    """The run's options from the parsed line and the prompts read for it; the options' own refusal of a door short of a flag or carrying another door's, a DoorError of fixed words, is a usage error, as the flags' are."""

    try:
        return Options(
            paths=args.input,
            out=args.out,
            score=args.score,
            similarity=args.similarity,
            seed=args.seed,
            drafters=args.drafters or (),
            reasoning=args.reasoning,
            candidates=args.candidates,
            scorers=args.scorers or (),
            pilot_scorers=args.pilot_scorers,
            embedder=args.embedder,
            endpoints=args.endpoints,
            reading=reading,
            source=args.source,
            log_folder=args.log_folder,
            log_list=args.log_list,
            code=code,
            queries=args.queries,
            facts=args.facts,
            redraft=args.redraft,
            limit=args.limit,
            workers=args.workers,
            window=args.window,
            ramp_start=args.ramp_start,
            cap_file=args.cap_file,
            retry=Retry(
                retries=args.retries, backoff=args.backoff, cap=args.backoff_cap
            ),
            tokenizer=args.tokenizer,
            truncation=budget_of(args),
            scrub_list=args.scrub_list,
            needles=args.needles,
            needle_kinds=args.kinds,
            prompts=prompts,
            picks=picks,
            max_calls=args.max_calls,
            queues=args.queues,
            staging=args.staging or (),
        )
    except DoorError as error:
        args.command.error(f"{error}")


def run_draft(args: argparse.Namespace) -> None:
    """Draft the sessions under args.input, or the picks under args.picks, into args.out, or under --dry-run count what a run would do, and print the report as JSON."""

    picks = door_of(args)
    if picks is None or not picks.sessions_only:
        calling_flags(args)
    if len(set(args.drafters or ())) < len(args.drafters or ()):
        args.command.error("--drafters names a model twice")

    scorers = args.scorers or ()
    if scorers and len(scorers) < 2:
        args.command.error("--scorers names one model: name two or more, averaged")

    ids = [model.id for model in [*scorers, *args.pilot_scorers]]
    if len(set(ids)) < len(ids):
        args.command.error("--scorers and --pilot-scorers name a model id twice")

    code = pinned_code(args.command)
    reading = None
    if picks is None and (args.queues is None or set_given(args)):
        reading = Reading(args.log_format, args.relay_patterns)

    prompts = words_of("--prompts", args.prompts, shipped, args.command)

    options = options_of(args, picks, reading, code, prompts)

    try:
        report = plan(options) if args.dry_run else draft(options)
    except StaleGeneratedError as error:
        args.command.error(f"{error}")
    except OSError as failure:
        raise SystemExit(f"root draft: {os_words(failure)}") from failure
    except RefusalError as error:
        raise SystemExit(f"root draft: {refused_detail(error)}") from error
    except ValidationError as error:
        raise SystemExit(f"root draft: {refused_record(error)}") from error
    except (ValueError, WorkerError, argparse.ArgumentTypeError) as error:
        raise SystemExit(f"root draft: {error}") from error

    print(report.model_dump_json(indent=2))


def add_budget_flags(parser: argparse.ArgumentParser) -> None:
    """The tier's drafted cut as the three flags of root draft, each filled from the reference cut: the threshold a tool output keeps whole under, and the head and the tail a cut one keeps."""

    parser.add_argument(
        "--tool-output-threshold",
        type=at_least_one,
        default=truncation.REFERENCE.threshold,
        metavar="TOKENS",
        help=(
            "the most tokens, under the tier's tokenizer, a tool output keeps whole in the drafter's view; "
            "one over it is cut to its head and its tail in that view alone, after the boilerplate strip: the "
            "record keeps the session under the reference cut root build stores, with the strip's count, and "
            "names this cut as the tier's drafted cut, which a run recuts to; never roomier than the "
            "reference cut on a side (default: %(default)s, the reference cut's)"
        ),
    )
    parser.add_argument(
        "--tool-output-head",
        type=count,
        default=truncation.REFERENCE.head,
        metavar="TOKENS",
        help="the most tokens of a cut tool output's start the drafter reads (default: %(default)s, the reference cut's)",
    )
    parser.add_argument(
        "--tool-output-tail",
        type=count,
        default=truncation.REFERENCE.tail,
        metavar="TOKENS",
        help="the most tokens of a cut tool output's end the drafter reads; with the head, at most the threshold (default: %(default)s, the reference cut's)",
    )


def add_input_flags(parser: Parser) -> None:
    """The input's doors and the set: a session log or a tier root by position, the picks folder with its files and flags, the queues artifact with its staged tiers, and the logs' format, source, folder and list."""

    parser.add_argument(
        "input",
        nargs="*",
        type=Path,
        metavar="input",
        help="a session log named outright, or under --log-format staging a tier root; the personal tier's logs under --queues; none under --picks. A folder of logs is --log-folder",
    )
    parser.add_argument(
        "--picks",
        type=folder_here,
        metavar="DIR",
        help=(
            "a survey's output folder, shortlist.json, summaries.jsonl and funnel.json by their names, in "
            "place of the logs: every pick read from the survey's atif folder when the folder holds one "
            "or --picks-atif names it, its document found through index.jsonl by the pick's run id and "
            "held to it by hash, no row of the source read, else re-read from its source at the revision "
            "funnel.json records, through the registry's reader and the survey's scrub; a trajectory "
            "pick drafted and a haystack pick written as a session with no trajectory, every pick so "
            "under --sessions-only; the input kind is this flag, never a path's "
            "shape. The end holds each list's lines and problems to its picks and refuses a mismatch, "
            "unless --limit capped the run (default: the session logs given)"
        ),
    )
    parser.add_argument(
        "--queues",
        type=file,
        metavar="FILE",
        help=(
            "the per-bucket queues artifact root queues wrote, in place of the walk over the logs: each bucket "
            "pulls its queue in order while its kept and its sessions in flight are under its quota, a drop "
            "pulls the next item, and the public and private buckets read their sessions from the staged tiers "
            "--staging names; a records file drafted under another artifact is another --out (default: none, "
            "the logs or the picks door)"
        ),
    )
    parser.add_argument(
        "--staging",
        nargs="+",
        type=folder,
        action=OnceFlag,
        metavar="ROOT",
        help=(
            "under --queues, the staged tiers the public and private buckets name sessions of, each folder named "
            "for its tier: a queued session is read from its row in sources/<source>/sessions.parquet, so its "
            "id is the writer's (default: none)"
        ),
    )
    parser.add_argument(
        "--picks-atif",
        type=folder_here,
        metavar="DIR",
        help=(
            "under --picks, the survey's atif folder when it lies outside the picks folder: index.jsonl and "
            "one document per run, as the survey writes them; the report's picks settings carry the index's "
            "sha256 beside the revision as the store read, which binds no resume, since the store writes the "
            "line the scan writes (default: the atif folder under --picks when the folder holds one, else "
            "every pick is re-read from the source)"
        ),
    )
    parser.add_argument(
        "--license",
        type=file_here,
        metavar="FILE",
        help=(
            "under --picks, the source's license text, whole, the source block's license_text on every "
            "line, which root build writes as the source's LICENSE.md; its sha256 in the report, held "
            "equal on a rerun"
        ),
    )
    parser.add_argument(
        "--max-calls",
        type=at_least_one,
        metavar="N",
        help=(
            "the most calls the estimate may plan: a plan past it is refused before any call, the calls "
            "and the cap said, and a dry run says the same and goes on; required under --picks, none "
            "under --sessions-only (default: no cap under the logs input)"
        ),
    )
    parser.add_argument(
        "--sessions-only",
        action="store_true",
        help=(
            "under --picks, write every pick of both lists as a session line with no trajectory and "
            "no call, the trajectories list's included, by source id in the picks' order, as the "
            "haystack picks are written: no model, no endpoint group and no --max-calls, each a "
            "usage error beside it; the report's picks block says so and counts each list's lines by "
            "the provenance's kind"
        ),
    )
    parser.add_argument(
        "--sources-dir",
        action="append",
        default=[],
        type=given_sources_dir,
        metavar="DIR",
        help=(
            "under --picks, a sources tree in the public package's own shape, loaded by path through "
            "the survey's own loader: registry.py at its root binding NAME and SOURCES, and pillar "
            "folders of adapter modules. Repeatable; the public registry comes first, each directory "
            "after it in order, and a source, adapter module or registry name present twice is refused "
            "by the position of the second; the shortlist's source is looked up in the merged registry, "
            "and the report's picks settings record each folder as typed (default: the public registry "
            "alone)"
        ),
    )
    parser.add_argument(
        "--cache",
        metavar="DIR",
        help=(
            "under --picks, the folder whole hub files are kept under, as the survey's --cache keeps them, "
            f"under the same rule as --out. Unset, {CACHE_VARIABLE} from the environment names it; empty, "
            "in either spelling, means no cache and the files streamed by range (default: no cache)"
        ),
    )
    parser.add_argument(
        "--hf-token-env",
        type=variable_name,
        metavar="VAR",
        help=(
            "under --picks, the name of the environment variable holding the hub's bearer token for a "
            "gated source, never the token itself: read once, handed to the hub client and never printed "
            "or written (default: none, an anonymous read)"
        ),
    )
    add_log_format_flags(parser, "the turn's whole text, trimmed", required=False)
    parser.add_argument(
        "--source",
        type=source_name,
        metavar="NAME",
        help=(
            "the source every session log's record is under, the name of its folder under sources/ "
            "in the tier root build writes: lowercase letters, digits, dots, dashes and underscores, "
            "the first a letter or digit; required with session logs, none under --picks or "
            "--log-format staging, whose sessions name their sources themselves"
        ),
    )
    parser.add_argument(
        "--log-folder",
        type=folder_here,
        metavar="DIR",
        help=(
            "a folder walked once for every *.jsonl under it, sorted by path, the agent-*.jsonl subagent "
            "logs left aside under --log-format claude-code: the set's folder form, beside the logs named "
            "outright, under a worker --log-format (default: none)"
        ),
    )
    parser.add_argument(
        "--log-list",
        type=file_here,
        metavar="FILE",
        help=(
            "a file naming one log per line, blank lines and lines opening with # passed over, each a "
            "regular file, a relative line under the file's own folder, read in the file's order: the "
            "set's list form, beside the logs named outright, under a worker --log-format; one of this "
            "and --log-folder (default: none)"
        ),
    )


def add_output_flags(parser: Parser) -> None:
    """The records file and the tier fact every line carries, the seed."""

    parser.add_argument(
        "--out",
        type=records_file,
        metavar="FILE",
        required=True,
        help=(
            "the records file, one JSON line per kept session in the shape root build takes, "
            "the run's report with every flag value but the endpoint's beside it as <stem>.report.json, and every "
            "candidate the scorers saw, with its scores, vector and outcome, as <stem>.candidates.jsonl: outside the "
            "repository, or inside it where git ignores. A rerun resumes after the sessions "
            "already there, and refuses a file whose report names other settings, the code it "
            "was drafted under among them"
        ),
    )
    parser.add_argument(
        "--seed",
        type=count,
        default=DEFAULT_SEED,
        help=f"the seed tier.yaml carries, which a run slices and stacks the sessions under (default: {DEFAULT_SEED})",
    )


def add_model_flags(parser: Parser) -> None:
    """The models on their endpoint groups: the drafters with their effort and candidate count, the scorers and the pilot scorers, the embedder, and the groups with their retry policy."""

    parser.add_argument(
        "--drafters",
        nargs="+",
        type=grouped_model,
        action=ModelFlag,
        metavar="NAME:ID",
        help=(
            "the models that write the candidates, each as NAME:model, the endpoint group's "
            "name, a colon and the id it knows, asked through the draft call, one run per group "
            "among them; required unless --sessions-only, which makes no call"
        ),
    )
    parser.add_argument(
        "--reasoning",
        choices=["low", "medium", "high", "none"],
        default=DEFAULT_REASONING,
        help=f"the reasoning effort every drafter runs under, or none to send no reasoning_effort (default: {DEFAULT_REASONING})",
    )
    parser.add_argument(
        "--candidates",
        type=at_least_one,
        default=DEFAULT_CANDIDATES,
        metavar="N",
        help=f"candidate queries per drafter per call, the full-detail one beside them, and candidate facts per drafter per query (default: {DEFAULT_CANDIDATES})",
    )
    parser.add_argument(
        "--scorers",
        nargs="+",
        type=grouped_model,
        action=ModelFlag,
        metavar="NAME:ID",
        help=(
            "the chat models, two or more, each as NAME:model, that read every candidate list "
            "against the whole session in one call each through the draft call on their groups' "
            "endpoints: three yes-or-no questions per candidate, the least probability its score "
            "from that scorer, the mean over the scorers the score the floor reads; a candidate a "
            "scorer declines is never kept; required unless --sessions-only, which makes no call"
        ),
    )
    parser.add_argument(
        "--pilot-scorers",
        nargs="+",
        type=grouped_model,
        action=ModelFlag,
        default=(),
        metavar="NAME:ID",
        help=(
            "chat models scoring every list beside the scorers, each as NAME:model: each score "
            "recorded under its id on the kept text's author and never averaged (default: none)"
        ),
    )
    parser.add_argument(
        "--embedder",
        type=grouped_model,
        action=ModelFlag,
        metavar="NAME:ID",
        help="the embedding model behind the similarity, as NAME:model, through the embed call on its group's endpoint; required unless --sessions-only, which makes no call",
    )
    add_endpoint_groups(
        parser,
        "URL/chat/completions, or URL/responses under --api responses, and URL/embeddings",
        f"{TWO_GROUPS} --drafters fast:example-a fast:example-b "
        "--scorers slow:example-scorer fast:example-b --embedder slow:example-embedding",
        RETRY,
        call="a worker's call",
        on=WORKER_FAILURES,
        past_cap=RUN_PAUSES,
        required=False,
    )


def add_selection_flags(parser: Parser) -> None:
    """What is kept: the score floor and the similarity ceiling the pilot measures, the queries and facts per session, the redraft rounds and the session limit."""

    parser.add_argument(
        "--score",
        type=probability,
        required=True,
        metavar="P",
        help="the floor a candidate's score reaches to stay, 0 to 1. No default: the pilot measures it",
    )
    parser.add_argument(
        "--similarity",
        type=cosine,
        required=True,
        metavar="COSINE",
        help="above it, a candidate's cosine similarity to one kept before it drops the candidate, above 0 and at most 1. No default: the pilot measures it",
    )
    parser.add_argument(
        "--queries",
        type=at_least_one,
        default=DEFAULT_QUERIES,
        metavar="N",
        help=f"the queries kept per session, one of them asking for full detail; a session with fewer after the redraft is dropped (default: {DEFAULT_QUERIES})",
    )
    parser.add_argument(
        "--facts",
        type=at_least_one,
        default=DEFAULT_FACTS,
        metavar="N",
        help=f"the least facts kept per query; a query with fewer after the redraft is dropped and the next runner-up comes in (default: {DEFAULT_FACTS})",
    )
    parser.add_argument(
        "--redraft",
        type=count,
        default=DEFAULT_REDRAFT,
        metavar="N",
        help=f"the rounds that name the kept candidates and ask for distinct ones while a session or a query is short (default: {DEFAULT_REDRAFT})",
    )
    parser.add_argument(
        "--limit",
        type=count,
        metavar="N",
        help="the first n sessions with no line in the records file yet, the pilot's five among them (default: all)",
    )


def add_pacing_flags(parser: Parser) -> None:
    """The sessions in flight: the ceiling, the ramp's start, the live cap file and the window per worker."""

    parser.add_argument(
        "--workers",
        type=at_least_one,
        default=DEFAULT_WORKERS,
        metavar="N",
        help=(
            "the most sessions in flight at once, each with workers of its own: from --ramp-start "
            "the width doubles per clean minute until the first minute with a call refused on a "
            "429 or held, then grows by two per clean minute, and halves when over two percent of "
            "a minute's calls were refused or held, never below 4 or --workers if lower; under "
            f"--picks also the row groups read from the source at once (default: {DEFAULT_WORKERS})"
        ),
    )
    parser.add_argument(
        "--ramp-start",
        type=at_least_one,
        default=DEFAULT_RAMP_START,
        metavar="N",
        help=f"sessions in flight when the run starts, held between the floor of 4 and --workers (default: {DEFAULT_RAMP_START})",
    )
    parser.add_argument(
        "--cap-file",
        type=Path,
        metavar="FILE",
        help="the live cap on the sessions in flight, an integer read when the run starts and at each minute, so the operator lowers or raises it without a restart; absent for no cap (default: the records file's name with .cap)",
    )
    parser.add_argument(
        "--window",
        type=at_least_one,
        default=DEFAULT_WINDOW,
        metavar="N",
        help=f"requests in flight at once within one session, per worker, each an endpoint call under the retry policy (default: {DEFAULT_WINDOW})",
    )


def add_file_flags(parser: Parser) -> None:
    """The files the run reads beside the input: the prompts file, the private replacement list, and the typed needle file with the kinds read."""

    parser.add_argument(
        "--prompts",
        type=prompts_file,
        metavar="FILE",
        help=(
            "the words the run puts to the models as a YAML file in the shape of prompts/draft.yaml: "
            "the drafter's system message, the full-detail phrase, the two user templates and the frame "
            "around them, and the scorer's words and yes-or-no questions per kind; the run drafts in "
            "its words, the report names the file by its sha256, and a records file drafted under "
            "other words is a new --out (default: prompts/draft.yaml under the repository root)"
        ),
    )
    parser.add_argument(
        "--scrub-list",
        type=file,
        metavar="FILE",
        help="the replacement list the scrub applies first: per line the text to replace, a tab, its replacement. Private, never in the repository (default: none)",
    )
    parser.add_argument(
        "--needles",
        type=file,
        metavar="FILE",
        help=(
            "the typed needle file: one JSON object per line, its id, kind and value; a record "
            "carrying an entry of the kinds read is dropped for a needle into the sidecar, named by "
            "kind and id, and only the file's sha256 enters the report. Private, never in the "
            f"repository (default: the file {NEEDLE_FILE} names, none when it is unset)"
        ),
    )
    parser.add_argument(
        "--kinds",
        type=needle_kinds,
        metavar="KIND,...",
        help=(
            "the kinds of needle the gate reads from the file, comma-separated, of "
            f"{', '.join(KINDS)} (default: the identifier kinds, {','.join(IDENTIFIER_KINDS)})"
        ),
    )


def add_draft(actions: Commands) -> None:
    """The draft action of the root branch: the drafting pipeline over one tier's sessions, into a records file the writer takes."""

    parser = actions.add_parser(
        "draft",
        help=(
            "one tier's queries and facts: the drafters' candidates scored against the whole "
            "session, de-duplicated by embedding, the top kept, one JSON line per kept session"
        ),
    )
    parser.description = (
        "The defaults are the values the owner runs with. The models, the endpoint groups and "
        "the two thresholds have none: a run names its models, each as NAME:model on one of its "
        "groups, and the pilot measures the thresholds. The cost is said before the first paid "
        "call and after the run. The report names the code the run ran under, a clean clone by "
        "its tree id over the code paths or an installed distribution by its version and hash: "
        "a clone with an uncommitted path under them is refused before any call, a dry run "
        "included, and a records file drafted under another code is another --out."
    )
    add_input_flags(parser)
    add_output_flags(parser)
    add_model_flags(parser)
    add_selection_flags(parser)
    add_pacing_flags(parser)
    parser.add_argument(
        "--tokenizer",
        type=named,
        default=REFERENCE,
        help=(
            f"the reference tokenizer behind every token count, the tier's too: a tiktoken "
            f"encoding, or {WORDS} for whitespace words. A tier's index sits under one tokenizer, "
            f"so another tokenizer means another tier (default: {REFERENCE})"
        ),
    )
    add_budget_flags(parser)
    add_file_flags(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "walk and count the sessions, say the estimate, send nothing, write nothing. The "
            f"count under a tiktoken encoding loads its file, fetched once on a cold cache; {WORDS} "
            "loads nothing"
        ),
    )
    parser.after_parse.extend((one_input, needle_default))
    parser.set_defaults(run=run_draft)

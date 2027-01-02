"""The grade leaf of the command tree: `thirdviewbench grade --profile FILE --reply FILE [--query FILE] [--baseline FILE] [--facts FILE] --judges NAME:MODEL...

--endpoint NAME --base-url URL --api-key-env VAR [--headers-env VAR] ... --out DIR
[--modality NAME] [--questions FILE] [flags]`, its argument types and its runner, registered by
the shared command module. The endpoint groups repeat, and each judge names its group as
NAME:model. The modality is image, the reply rendered and attached, or text, its Markdown in the
prompt with nothing rendered; the questions are one set of words under both.
"""

import argparse
import sys
from pathlib import Path

from thirdviewbench.arguments import (
    CLASSIFY_CALL,
    CLASSIFY_FAILURES,
    RUN_PAUSES,
    SCRATCH_VARIABLE,
    TWO_GROUPS,
    Commands,
    GivenFolder,
    ModelFlag,
    PlacedError,
    add_endpoint_groups,
    at_least_one,
    given_output_folder,
    grouped_model,
    refusal,
    scratch_store,
    shipped_read,
    why,
)
from thirdviewbench.code import pinned_code
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.votes import MODALITIES
from thirdviewbench.data.audit.call.classify import CLASSIFY_PROMPTS
from thirdviewbench.data.audit.call.classify import shipped as classify_prompts
from thirdviewbench.profile.check import check_profile
from thirdviewbench.profile.graders import questions as grader_questions
from thirdviewbench.profile.graders.records import NamedProfile
from thirdviewbench.profile.graders.run import (
    DEFAULT_WINDOW,
    VOTES_FILE,
    GradeError,
    InputError,
    Judges,
    Options,
    PublishedError,
    Queried,
    grade,
    out_file,
)
from thirdviewbench.profile.graders.store import OtherRunError, StoreError
from thirdviewbench.profile.resolve import profile_hash, profile_name
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.retry import RETRY, Retry
from thirdviewbench.workers import StaleGeneratedError


def grader_questions_file(
    text: str,
) -> question_sets.SetSource[grader_questions.GraderSet]:
    """The graders' question set of the file at `text`, read here so a missing or malformed file is refused before any worker."""

    try:
        return question_sets.read_set(Path(text), grader_questions.GraderSet)
    except OSError as error:
        refuse(refusal(why(error)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def profile_file(text: str) -> NamedProfile:
    """The profile file at `text` as profile check resolves it, over the base.yaml beside it, read here so a malformed file is refused before any worker, by each problem's place and never by its text.

    base.yaml itself is the fragment it is, not a profile. The name is read from the path as
    typed, as profile check names a member, so a bare name from inside a linked folder names no
    physical folder.
    """

    try:
        checked = check_profile(Path(text))
    except OSError as error:
        refuse(refusal(why(error)))

    if checked.problems:
        raise argparse.ArgumentTypeError(f"{'; '.join(checked.problems)}")

    profile = checked.profile
    if profile is None:
        raise argparse.ArgumentTypeError(f"{checked.lines[0]}")

    name = profile_name(Path(text))

    return NamedProfile(name, profile, profile_hash(profile))


def text_file(text: str) -> str:
    """The UTF-8 text of the file at `text`, read here so a missing or undecodable file is refused before any worker, by name."""

    try:
        return Path(text).read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        reason, start = error.reason, error.start
        refuse(argparse.ArgumentTypeError(f"not UTF-8 text, {reason} at byte {start}"))
    except OSError as error:
        refuse(refusal(why(error)))


def facts_file(text: str) -> tuple[str, ...]:
    """The lines of the file at `text`, the query's facts one per line, judged as the query's input judges them."""

    return tuple(text_file(text).splitlines())


def queried(args: argparse.Namespace) -> Queried | None:
    """The query with the baseline and the facts as the flags give them, None without --query, each refusal one line: a baseline or facts without the query, or a blank among them."""

    needing = [
        grader
        for grader, given in (("skim", args.baseline), ("facts", args.facts))
        if given is not None
    ]
    if needing and args.query is None:
        verb = "needs" if len(needing) == 1 else "need"
        args.command.error(
            f"{' and '.join(needing)} {verb} --query: the prompts carry the reader's request"
        )

    if args.query is None:
        return None

    try:
        return Queried(args.query, args.baseline, args.facts)
    except InputError as error:
        args.command.error(f"{error}")


def out_place(out: GivenFolder, error: OSError) -> str:
    """Where the line says an OS error of the run happened: a file under --out by the folder's given spelling, else the flag alone, for an error naming no file, a parent of --out or a file elsewhere, whose resolved path no line may carry."""

    file = out_file(out, error)
    if file is None:
        return "--out"

    return out.as_given(file)


def run_grade(args: argparse.Namespace) -> None:
    """Grade args.reply under args.profile with every judge: the paid-call count on stderr before the first classify call, one vote per answer in votes.jsonl under --out, and the count published on stdout.

    Exit 1 on a worker or judge failure, 2 on an input the run cannot take; a failure is said by
    place and kind, never by a worker's or a route's words.
    """

    questions = args.questions
    if questions is None:
        questions = shipped_read(args.command, grader_questions.shipped, "--questions")
    prompts = shipped_read(args.command, classify_prompts, CLASSIFY_PROMPTS)

    asked = queried(args)
    try:
        judges = Judges(tuple(args.judges))
    except InputError as error:
        args.command.error(f"--judges: {error}")

    # The render scratch is an image run's alone: a text run renders nothing and reads neither the flag nor the variable.
    scratch = None
    if args.modality == "image":
        scratch = scratch_store(args.scratch, args.out.path, args.command)
    code = pinned_code(args.command)

    try:
        options = Options(
            prompts=prompts,
            profile=args.profile,
            reply=args.reply,
            judges=judges,
            endpoints=args.endpoints,
            out=args.out,
            questions=questions,
            code=code,
            modality=args.modality,
            queried=asked,
            scratch=scratch,
            retry=Retry(
                retries=args.retries, backoff=args.backoff, cap=args.backoff_cap
            ),
            window=args.window,
        )
    except InputError as error:
        args.command.error(f"{error}")

    try:
        votes = grade(options)
    except PublishedError:
        args.command.error(
            f"--out: {options.out.as_given(VOTES_FILE)} is already there: a run publishes once, and a "
            "rerun after a failure goes into the same folder while votes.jsonl is not there yet"
        )
    except OtherRunError as error:
        args.command.error(f"--out: {error}")
    except StaleGeneratedError as error:
        args.command.error(f"{error}")
    except (GradeError, PlacedError, StoreError) as error:
        print(f"grade: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    except OSError as error:
        print(
            f"grade: {out_place(options.out, error)}: {why(error)}",
            file=sys.stderr,
        )
        raise SystemExit(1) from error

    print(f"{len(votes)} vote(s) in {options.out.as_given(VOTES_FILE)}")


def add_grade(commands: Commands) -> None:
    """The grade branch, registered by the shared command module."""

    parser = commands.add_parser(
        "grade",
        help=(
            "one vote per judge question over a reply, its render attached or its Markdown in the "
            "prompt by --modality: skim against the no-rule baseline in both orders, the query's "
            "facts each present, placed and reachable, and the profile's check lines one by one; "
            "the graders run are the inputs given"
        ),
    )
    parser.description = (
        "Exit 0 once votes.jsonl is written under --out, 1 on a worker or judge failure, "
        "2 on an input the run cannot take. Every answer is kept in answers.jsonl under --out "
        "the moment the judge's worker writes it, under the reply, the baseline, the question "
        "set, the modality, the render settings and the profile, keyed by its judge as "
        "NAME:model, which --judges defines, the modality, its question and its request, so a "
        "run after a failure or an interrupt into the same folder pays only for what is "
        "missing; a folder of another reply, baseline, set, modality, settings, profile or code "
        "is refused, and the store stays beside the published votes as the receipt that made "
        "the rerun free. The store's identity is the group's NAME, never its URL: a rerun with "
        "the same NAME pointed at another URL carries the earlier answers, and renaming the "
        "group buys them again. The header names the code the run ran under, a clean clone by "
        "its tree id over the code paths or an installed distribution by its version and hash: "
        "a clone with an uncommitted path under them is refused before any call."
    )
    parser.add_argument(
        "--profile",
        type=profile_file,
        required=True,
        metavar="FILE",
        help=(
            "the reader profile, resolved over the base.yaml beside it as profile check resolves it: "
            "its reader line goes into every request, and its check lines, when it has any, are the checklist"
        ),
    )
    parser.add_argument(
        "--reply",
        type=text_file,
        required=True,
        metavar="FILE",
        help="the reply's Markdown, as the model wrote it, not blank",
    )
    parser.add_argument(
        "--query",
        type=text_file,
        metavar="FILE",
        help=(
            "the reader's request, as text, which every grader's prompts carry: required beside "
            "--baseline or --facts; alone, the checklist's prompts carry it, so a check line may "
            "refer to the question (default: the checklist asks without it)"
        ),
    )
    parser.add_argument(
        "--baseline",
        type=text_file,
        metavar="FILE",
        help="the no-rule reply's Markdown; with it skim runs, the pair in both orders (default: no skim)",
    )
    parser.add_argument(
        "--facts",
        type=facts_file,
        metavar="FILE",
        help="the query's facts, one per line, none blank; with it the facts grader runs, every question per fact (default: no facts)",
    )
    parser.add_argument(
        "--modality",
        choices=MODALITIES,
        default="image",
        metavar="NAME",
        help=(
            "how the judges are given the reply, and the baseline: image, rendered through the "
            "render worker and attached as its first screen and, when the page is taller and "
            "within the cutoff, its full page, the reader's view; text, its Markdown as the "
            "model wrote it in the request's state, nothing rendered and no browser started, a "
            "text grader's view. The questions are one set of words under both, so a run under "
            "each over one reply measures the modality alone, and every vote and kept answer "
            "says which (default: image)"
        ),
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        type=grouped_model,
        action=ModelFlag,
        required=True,
        metavar="NAME:MODEL",
        help=(
            "the judge models after one --judges, each as NAME:model, the endpoint group's name, "
            "a colon and the id that endpoint knows, each named once and asked every question "
            "through the classify call, one run per judge on its own group's endpoint"
        ),
    )
    add_endpoint_groups(
        parser,
        "URL/chat/completions, or URL/responses under --api responses",
        f"{TWO_GROUPS} --judges fast:example-judge slow:example-judge",
        RETRY,
        call=CLASSIFY_CALL,
        on=CLASSIFY_FAILURES,
        past_cap=RUN_PAUSES,
    )
    parser.add_argument(
        "--out",
        type=given_output_folder,
        required=True,
        metavar="DIR",
        help="where answers.jsonl and votes.jsonl go, and under --modality image renders/ unless --scratch names its store: outside the repository, or inside it where git ignores, holding no votes.jsonl yet, and no answers.jsonl of another run",
    )
    parser.add_argument(
        "--scratch",
        metavar="DIR",
        help=(
            "where renders/ goes in place of --out under --modality image, under the same rule: "
            "outside the repository, or inside it where git ignores, and apart from --out, neither "
            "above it nor under it. The store and the votes never go there, since a node "
            f"restart may wipe it. Unset, {SCRATCH_VARIABLE} from the environment names it; empty, "
            "in either spelling, keeps the renders under --out (default: under --out)"
        ),
    )
    parser.add_argument(
        "--questions",
        type=grader_questions_file,
        metavar="FILE",
        help=(
            "a question set in the shape of prompts/graders.yaml, the template and every question "
            "text: the run asks in its words and every vote carries the file's sha256 (default: "
            "prompts/graders.yaml under the repository root)"
        ),
    )
    parser.add_argument(
        "--window",
        type=at_least_one,
        default=DEFAULT_WINDOW,
        metavar="N",
        help=f"requests in flight at once in each worker (default: {DEFAULT_WINDOW})",
    )
    parser.set_defaults(run=run_grade)

"""The calibrate leaf of the command tree: `thirdviewbench calibrate --votes DIR... --replies DIR --labels FILE --profile FILE... --judges NAME:MODEL... --out DIR [--modality NAME] [--questions FILE]`.

The calibration gate: per profile given, skim, facts and every check line of the stored votes
against the reader's labels on the stored replies, under the current panel, question set and
modality, calibrated or greyed, the record written whole under --out. No model is called and
nothing is rendered: the votes are the ones grade published, read back under their contract.
"""

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from thirdviewbench.arguments import (
    Commands,
    GivenFolder,
    ModelFlag,
    OnceFlag,
    PlacedError,
    file,
    given_existing_folder,
    given_output_folder,
    grouped_model,
    placed_at,
    shipped_read,
    why,
)
from thirdviewbench.contracts.calibration_gate import GateRecord, ProfileGate
from thirdviewbench.contracts.refusal import (
    Place,
    RefusalError,
    line_place,
    refuse,
    stored_detail,
)
from thirdviewbench.contracts.root import is_blank
from thirdviewbench.contracts.run import MEMBER_NAME
from thirdviewbench.contracts.votes import MODALITIES, Vote
from thirdviewbench.data.audit.call.classify import CLASSIFY_PROMPTS
from thirdviewbench.data.audit.call.classify import shipped as classify_prompts
from thirdviewbench.profile.graders import questions as grader_questions
from thirdviewbench.profile.graders.cli import grader_questions_file, profile_file
from thirdviewbench.profile.graders.questions import GraderSet
from thirdviewbench.profile.graders.records import NamedProfile, Written
from thirdviewbench.profile.graders.run import VOTES_FILE, InputError, Judges
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_file_at, is_folder_at
from thirdviewbench.run.replay.store import PART, store_record
from thirdviewbench.score.calibrate_agreement import (
    AskedNames,
    Current,
    PlacedVote,
    Replies,
    StoredReply,
    gate,
)
from thirdviewbench.score.calibrate_labels import REPLY_ID, CalibrateError, read_labels

# The record under --out, which the score command reads before it shows a profile's score, and the part file the store writes it through before the replace.
GATE_FILE = "calibration-gate.json"
PART_FILE = f"{GATE_FILE}{PART}"

# A profile's name as the record carries it, one member of a rule set: a reader's folder and stem, or a standalone file's stem. A spelling outside it, an uppercase file's, is refused at the flag, never at the record.
PROFILE_SHAPE = re.compile(rf"^{MEMBER_NAME}$")

# A reply file's suffix under a pair folder; its stem is the reply's id.
REPLY_SUFFIX = ".md"

# How the stale votes are said on stderr, once, after their count.
STALE = "stale vote(s) left out: by a judge outside --judges, or under another question set, classify prompts file or modality"

# How the pairs skim leaves out are said on stderr, one line per kind after its count over the profiles.
LEFT_OUT = "skim pair(s) left out over the profiles"
LEFT_OUT_KINDS = (
    ("identical", "the two replies are one text"),
    ("no_preference", "no reader preference in the skim cells"),
)

# How the rows with no current vote are said on stderr, once, after their count.
UNVOTED = "labeled row(s) with no current vote, counted as disagreeing"


def rule_named_profile(text: str) -> NamedProfile:
    """The profile file as grade resolves and names it, its name held to the shape the record carries.

    Raises:
        argparse.ArgumentTypeError: the name is outside the shape, said by the kind alone.
    """

    named = profile_file(text)
    if PROFILE_SHAPE.fullmatch(named.name) is None:
        raise argparse.ArgumentTypeError("not a rule name")

    return named


def reply_text(place: str, path: Path) -> str:
    """A stored reply's text.

    Raises:
        OSError: the file cannot be read.
        CalibrateError: the file is not UTF-8, said by the decoder's reason and the byte, or blank.
    """

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        reason, start = error.reason, error.start
        refuse(CalibrateError(f"{place}: not UTF-8 text, {reason} at byte {start}"))

    if is_blank(text):
        raise CalibrateError(f"{place}: blank")

    return text


def reply_files(number: int, pair: Path) -> list[Path]:
    """The two reply files of the pair folder at `number`, in name order.

    Raises:
        OSError: the folder cannot be listed.
        CalibrateError: an entry that is no reply file, or another count than two.
    """

    entries = sorted(pair.iterdir())
    for position, entry in enumerate(entries, 1):
        is_reply = entry.suffix == REPLY_SUFFIX and is_file_at(entry)
        if not is_reply or REPLY_ID.fullmatch(entry.stem) is None:
            raise CalibrateError(
                f"pair folder {number}, entry {position}: no reply file"
            )

    if len(entries) != 2:
        raise CalibrateError(
            f"pair folder {number} holds {len(entries)} reply file(s), 2 wanted"
        )

    return entries


def read_replies(given: GivenFolder) -> Replies:
    """The stored replies under the folder: one folder per pair named by its id, each holding its two replies as <id>.md, every id and every text once across the folder.

    Raises:
        OSError: a folder cannot be listed or a file read.
        CalibrateError: an entry that is no pair folder or no reply file, a pair of another count than two, a reply that is not UTF-8 or blank, an id or a text given again, or no pair at all; each by the entries' positions and the kind.
    """

    by_id: dict[str, StoredReply] = {}
    by_hash: dict[str, StoredReply] = {}
    for number, pair in enumerate(sorted(given.path.iterdir()), 1):
        if not is_folder_at(pair) or REPLY_ID.fullmatch(pair.name) is None:
            raise CalibrateError(f"entry {number} is no pair folder")

        for position, path in enumerate(reply_files(number, pair), 1):
            place = f"pair folder {number}, entry {position}"
            written = Written(reply_text(place, path))
            if path.stem in by_id:
                raise CalibrateError(f"{place}: a reply id an earlier entry holds")

            if written.text_hash in by_hash:
                raise CalibrateError(f"{place}: the text of an earlier reply")

            reply = StoredReply(
                path.stem, pair.name, written.text_hash, len(written.text.split())
            )
            by_id[reply.id] = reply
            by_hash[reply.text_hash] = reply

    if not by_id:
        raise CalibrateError("holds no pair folder")

    return Replies(by_id, by_hash)


def vote_at(place: Place, raw: bytes) -> Vote:
    """The vote one line of a votes file holds.

    Raises:
        CalibrateError: the line is no JSON or outside the votes contract, by its place and the first problem's field and kind.
    """

    try:
        return validated(loaded_json(raw), Vote, strict=True)
    except JsonLineError:
        refuse(CalibrateError(f"{place}: no JSON"))
    except RefusalError as refused:
        refuse(CalibrateError(f"{place}: {stored_detail(refused)}"))


def read_votes(folders: Sequence[GivenFolder]) -> list[PlacedVote]:
    """Every vote of every run folder's votes.jsonl, each with its folder as given and its line.

    Raises:
        PlacedError: a votes file cannot be read, placed at the file as the command line spells it.
        CalibrateError: a file holding no vote, or a line that is no JSON or outside the contract.
    """

    votes: list[PlacedVote] = []
    for given in folders:
        spelled = given.as_given(VOTES_FILE)
        with placed_at(spelled):
            data = (given.path / VOTES_FILE).read_bytes()

        lines = list(every_line_of(data))
        if not lines:
            raise CalibrateError(f"{spelled}: holds no vote")

        for number, raw in lines:
            vote = vote_at(line_place(spelled, number), raw)
            votes.append(PlacedVote(given.given, number, vote))

    return votes


def questions_of(args: argparse.Namespace) -> SetSource[GraderSet]:
    """The current question set: --questions, else the repository's file, prompts/graders.yaml, its reading refused as the command's usage error."""

    if args.questions is not None:
        source: SetSource[GraderSet] = args.questions
        return source

    command: argparse.ArgumentParser = args.command
    return shipped_read(command, grader_questions.shipped, "--questions")


def read_under[Item](
    flag: str, read: Callable[[], Item], command: argparse.ArgumentParser
) -> Item:
    """An input read, its refusal the command's usage error under the flag: an OS error by the place the reader gave it and its kind, else its kind alone; a shape fault by the reader's words."""

    try:
        return read()
    except PlacedError as placed:
        command.error(f"{flag}: {placed}")
    except OSError as failure:
        command.error(f"{flag}: {why(failure)}")
    except CalibrateError as refused:
        command.error(f"{flag}: {refused}")


def record_place(out: GivenFolder) -> Place:
    """The record under --out as every line names it: by the folder's given spelling, never its resolved path."""

    return out.as_given(GATE_FILE)


def failed_at(out: GivenFolder, error: OSError) -> str:
    """Where a write under --out failed, as a line names it: the record or its part file by --out's spelling, whichever the error names, else the flag alone, whose resolved path no line may carry."""

    named = [
        Path(name).name
        for name in (error.filename2, error.filename)
        if name is not None
    ]
    for fixed in (GATE_FILE, PART_FILE):
        if fixed in named:
            return out.as_given(fixed)

    return "--out"


def failing(found: ProfileGate) -> list[str]:
    """The columns a greyed profile fails, each with its counts: skim against the baseline's, facts, and every check line by its place."""

    said = []
    if not found.skim.passes:
        baseline = found.skim.word_count_baseline.agreed
        said.append(
            f"skim {found.skim.agreed}/{found.skim.rows} against the word-count baseline's {baseline}"
        )

    if not found.facts.passes:
        said.append(f"facts {found.facts.agreed}/{found.facts.rows}")

    said.extend(
        f"check line {check.place} {check.agreed}/{check.rows}"
        for check in found.checks
        if not check.passes
    )

    return said


def verdict_line(found: ProfileGate) -> str:
    """One profile's line on stdout: its name, its verdict, and for a greyed one the columns it fails."""

    line = f"{found.profile}: {found.verdict}"
    columns = failing(found)
    if columns:
        line = f"{line}: {', '.join(columns)}"

    return line


def said_once(record: GateRecord) -> list[str]:
    """What stderr says after the gate, a line each with its count: the stale votes left out, the labels' check columns no line carries, the rows with no current vote, and the pairs skim left out by kind."""

    lines = []
    stale = sum(found.stale for found in record.profiles)
    if stale:
        lines.append(f"{stale} {STALE}")

    if record.unmatched_columns:
        lines.append(
            f"--labels: {record.unmatched_columns} check column(s) match no line of the profiles given"
        )

    unvoted = sum(found.unvoted for found in record.profiles)
    if unvoted:
        lines.append(f"{unvoted} {UNVOTED}")

    for kind, words in LEFT_OUT_KINDS:
        count = sum(getattr(found.skim.left_out, kind) for found in record.profiles)
        if count:
            lines.append(f"{count} {LEFT_OUT}: {words}")

    return lines


def run_calibrate(args: argparse.Namespace) -> None:
    """Decide every profile over the stored votes and the labels, write the record under --out, and say each verdict on stdout.

    Exit 2 on an input the gate cannot take, said by the flag, the place and the kind; 1 when
    the record cannot be written, said by the file that failed under --out and the errno's kind.
    """

    questions = questions_of(args)
    try:
        judges = Judges(tuple(args.judges))
    except InputError as refused:
        args.command.error(f"--judges: {refused}")

    prompts = shipped_read(args.command, classify_prompts, CLASSIFY_PROMPTS)
    held = Current(
        judges.ids,
        questions_sha256=questions.sha256,
        prompts_sha256=prompts.sha256,
        modality=args.modality,
        asked=AskedNames.of(questions.texts),
    )
    command = args.command
    labels = read_under("--labels", lambda: read_labels(args.labels), command)
    replies = read_under("--replies", lambda: read_replies(args.replies), command)
    votes = read_under("--votes", lambda: read_votes(args.votes), command)
    try:
        record = gate(args.profiles, votes, replies, labels, held)
    except CalibrateError as unplaced:
        command.error(f"{unplaced}")

    for line in said_once(record):
        print(line, file=sys.stderr)

    out: GivenFolder = args.out
    try:
        store_record(out.path / GATE_FILE, record)
    except OSError as failure:
        print(f"calibrate: {failed_at(out, failure)}: {why(failure)}", file=sys.stderr)
        raise SystemExit(1) from failure

    for found in record.profiles:
        print(verdict_line(found))
    print(f"gate record in {record_place(out)}")


def add_calibrate(commands: Commands) -> None:
    """The calibrate branch, registered by the shared command module."""

    parser = commands.add_parser(
        "calibrate",
        help=(
            "the calibration gate: per profile, skim, facts and every check line of the stored "
            "votes against the reader's labels on the stored replies, calibrated or greyed, "
            "the record under --out; no model is called"
        ),
    )
    parser.description = (
        "Exit 0 once the record is written under --out, 1 when it cannot be, 2 on an input "
        "the gate cannot take. Each column passes when the panel's verdict, a majority of "
        "--judges with an even split failing and a yes-or-no answer read as yes from one "
        "half, agrees with the label on at least nine in ten of the rows that carry one; a "
        "cell of na leaves the row out. Skim is read on the fail-pass pairs alone, each pair "
        "a row under each order, and passes only above the word-count baseline, the shorter "
        "reply picked, on the same rows; facts is a majority per fact and question then all "
        "yes; a check line is keyed by its text's sha256, so a reordered list carries the "
        "other lines' labels across and greys the changed line alone; the outcome column is "
        "reported and never gated; it enters no row set and no verdict. A profile is "
        "calibrated when skim, facts and every check line pass, else greyed. The gate "
        "recomputes under --judges, --questions, the classify prompts file and --modality as given: a vote by another "
        "judge, or under another set, classify prompts file or modality, is stale, left out and counted once on "
        "stderr, and the columns are read from the votes that remain. Every stored reply has "
        "a labels row; a labeled row with no current vote has no verdict and counts as "
        "disagreeing, said once by count; only an na cell leaves a denominator. A pair with "
        "one skim order present, and facts votes naming another fact or query at one "
        "position, are refused; a question the set asks with no vote and a split with no "
        "majority are no verdict. The record names the "
        "panel, the question set's sha256, the modality, the pass line and its "
        "scoring version, the labels file's sha256 and each profile's hash; the same inputs "
        "write the same bytes."
    )
    parser.add_argument(
        "--votes",
        nargs="+",
        type=given_existing_folder,
        action=OnceFlag,
        required=True,
        metavar="DIR",
        help=(
            "grade run folders after one --votes, each holding the votes.jsonl it published; "
            "every vote is read, one under a profile outside --profile is refused, and a "
            "judge's second vote on one question is refused too"
        ),
    )
    parser.add_argument(
        "--replies",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help=(
            "the stored replies: one folder per pair named by its id, holding its two replies "
            "as <id>.md, the text every vote names by its sha256; every id and every text once"
        ),
    )
    parser.add_argument(
        "--labels",
        type=file,
        required=True,
        metavar="FILE",
        help=(
            "the reader's labels as CSV: the columns reply, skim, facts, one "
            "check:<text sha256>:<profile sha256>:<place> per check line, the place under "
            "10000, and outcome last; every cell yes, no or na, one row per stored reply"
        ),
    )
    parser.add_argument(
        "--profile",
        dest="profiles",
        nargs="+",
        type=rule_named_profile,
        action=OnceFlag,
        required=True,
        metavar="FILE",
        help=(
            "the profiles decided, after one --profile, each resolved over the base.yaml "
            "beside it as profile check resolves it; a vote names one by the resolved hash, "
            "and the record names each by its path form as typed"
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
            "the current panel, each judge as NAME:model as --judges named it to grade, each "
            "once; no endpoint group is needed, since the gate calls no model"
        ),
    )
    parser.add_argument(
        "--modality",
        choices=MODALITIES,
        default="image",
        metavar="NAME",
        help="the current modality, image or text, as grade was given it (default: image)",
    )
    parser.add_argument(
        "--questions",
        type=grader_questions_file,
        metavar="FILE",
        help=(
            "the current question set, whose sha256 every vote counted carries (default: "
            "prompts/graders.yaml under the repository root)"
        ),
    )
    parser.add_argument(
        "--out",
        type=given_output_folder,
        required=True,
        metavar="DIR",
        help=(
            f"where {GATE_FILE} goes, written whole and replaced on a rerun: outside the "
            "repository, or inside it where git ignores"
        ),
    )
    parser.set_defaults(run=run_calibrate)

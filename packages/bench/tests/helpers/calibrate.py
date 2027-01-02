"""The calibration gate's tests' shared pieces over the hand-written example under tests/data/calibrate: its files, its three profiles resolved as the command resolves them, the truth every label is written from, and the rows and text of the labels file.

The votes the example judges cast live in helpers.calibrate_votes. Every reply, line and label
is hand-written with example names; no reader's real data enters.
"""

from collections.abc import Sequence

from thirdviewbench.contracts.calibration_gate import (
    CHECK_WORD,
    FACTS_COLUMN,
    OUTCOME_COLUMN,
    REPLY_COLUMN,
    SKIM_COLUMN,
    Cell,
    CheckKey,
    LabelsRow,
)
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.cli import profile_file
from thirdviewbench.profile.graders.records import NamedProfile
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "calibrate"
PROFILES = DATA / "profiles" / "tier"
REPLIES = DATA / "replies"
LABELS = DATA / "labels.csv"

# The three profiles the gate decides over: the guide with two check lines over its base, the control with one line of its own, and the neutral with one, standing alone.
GUIDE = PROFILES / "example" / "guide.yaml"
CONTROL = PROFILES / "example" / "control.yaml"
NEUTRAL = PROFILES / "baselines" / "neutral.yaml"
PROFILE_FILES = (GUIDE, CONTROL, NEUTRAL)

# The nine pairs under the replies folder: eight fail-pass pairs, the odd reply failing and the even one passing, then one fail-fail pair.
PAIRS = tuple(f"pair-{number}" for number in range(1, 10))
FAIL_FAIL = PAIRS[-1]


def replies_of(pair: str) -> tuple[str, str]:
    """The two replies of a pair, the odd one first: r01 and r02 under pair-1, and so on."""

    number = int(pair.rpartition("-")[2])

    return f"r{2 * number - 1:02d}", f"r{2 * number:02d}"


REPLY_IDS = tuple(reply for pair in PAIRS for reply in replies_of(pair))

# Where the labels file leaves a cell not applicable: the guide's first line and the neutral's line on the last eight replies, and skim on the last two pairs.
UNLABELED_CHECK_REPLIES = frozenset(REPLY_IDS[10:])
UNLABELED_SKIM_PAIRS = frozenset({PAIRS[7], FAIL_FAIL})


def pair_of(reply: str) -> str:
    """The pair a reply belongs to, by its number."""

    return PAIRS[(int(reply[1:]) - 1) // 2]


def passes(reply: str) -> bool:
    """Whether the reply is a passing one: the even reply of a fail-pass pair, neither of the fail-fail pair."""

    return int(reply[1:]) % 2 == 0 and reply not in replies_of(FAIL_FAIL)


def truth(reply: str) -> Cell:
    """What every yes-or-no cell and every honest judge says of the reply: yes for a passing reply, no for a failing one."""

    if passes(reply):
        return "yes"

    return "no"


def named_profiles() -> list[NamedProfile]:
    """The three example profiles resolved through the grade command's own type, in PROFILE_FILES' order."""

    return [profile_file(str(path)) for path in PROFILE_FILES]


def check_keys(profiles: Sequence[NamedProfile]) -> list[CheckKey]:
    """The check columns of the labels file: every profile's check lines in order, each keyed by its text hash with the profile's hash and the line's place beside."""

    return [
        CheckKey(text_hash=text_hash(line), profile_hash=profile.hash, place=place)
        for profile in profiles
        for place, line in enumerate(profile.profile.check or [])
    ]


def expected_row(reply: str) -> LabelsRow:
    """The labels row of a reply as the truth writes it: skim and the sparse columns not applicable where the file leaves them, every other cell the truth."""

    sparse: Cell = "na" if reply in UNLABELED_CHECK_REPLIES else truth(reply)
    skim: Cell = "na" if pair_of(reply) in UNLABELED_SKIM_PAIRS else truth(reply)

    return LabelsRow(
        reply=reply,
        skim=skim,
        facts=truth(reply),
        checks=[sparse, truth(reply), truth(reply), sparse],
        outcome=truth(reply),
    )


def expected_rows() -> list[LabelsRow]:
    """Every reply's row, in the replies' order."""

    return [expected_row(reply) for reply in REPLY_IDS]


def header_of(keys: Sequence[CheckKey]) -> list[str]:
    """The labels file's header: the fixed columns around one check column per key."""

    checks = [
        f"{CHECK_WORD}:{key.text_hash}:{key.profile_hash}:{key.place}" for key in keys
    ]

    return [REPLY_COLUMN, SKIM_COLUMN, FACTS_COLUMN, *checks, OUTCOME_COLUMN]


def cells_of(row: LabelsRow) -> list[str]:
    """A row's cells in the file's column order."""

    return [row.reply, row.skim, row.facts, *row.checks, row.outcome]


def labels_text(keys: Sequence[CheckKey], rows: Sequence[LabelsRow]) -> str:
    """The labels file's text over the keys and rows: one header line, one line per row, comma-separated, as the example file is written."""

    lines = [header_of(keys), *(cells_of(row) for row in rows)]

    return "".join(",".join(line) + "\n" for line in lines)

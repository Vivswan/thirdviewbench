"""The fixed words every tune record is spelt with: the hash, session-id and file-stem patterns, the shadow rule and lock statement, the check names and faults, the split names, the verdict words, the error table's file name, and the reason enumeration."""

from typing import Annotated, Literal, get_args

from pydantic import Field

from thirdviewbench.contracts.refusal import TEXT_RULE, Reason, RuleError, listed
from thirdviewbench.contracts.sessions import SHA256
from thirdviewbench.data.tune.constants import (
    SESSION_HASH_LENGTH,
    SHADOW_RULE,
    STATEMENT,
)

# A sha256 as the records spell one: lowercase hex, the audit's pattern.
Sha256 = Annotated[str, Field(pattern=SHA256), TEXT_RULE]


# A session id as a proposer sees it: the first SESSION_HASH_LENGTH hex digits of a salted sha256, a figure and never the id itself.
ANONYMIZED = rf"^[0-9a-f]{{{SESSION_HASH_LENGTH}}}$"


Anonymized = Annotated[str, Field(pattern=ANONYMIZED), TEXT_RULE]


# The one rule the shadow-model lock is chosen by and the lock's one statement, each the one value its field carries.
# What a file's stem carries, as a Candidate record names its set and the loop names a candidate
# file: no slash (spelt \x2f, so the pattern's own words carry none), no control character, no
# leading whitespace, at most 255 characters; a leading underscore or dot as a file name has one.
# The stem is the file's own and an argument's as given, which no line prints.
STEM = r"^[^\s\x2f\x00-\x1f\x7f][^\x2f\x00-\x1f\x7f]{0,254}$"


FileStem = Annotated[str, Field(pattern=STEM), TEXT_RULE]


ShadowRuleWord = Literal[
    "the model with the higher find stratified Tune AP_comb, 0.5 Tune_random and 0.5 "
    "Tune_keyword; a tie goes to the first named"
]


LockStatement = Literal[
    "no question set edit, no round and no re-scoring of Val after this; the sealed set is "
    "read once, by the replay, under the operating thresholds here"
]
assert get_args(ShadowRuleWord) == (SHADOW_RULE,) and get_args(LockStatement) == (
    STATEMENT,
)


# The three checks of a validation, by name, in their order.
CheckName = Literal[
    "canonical leaves active",
    "auxiliary texts kept",
    "changed places tagged",
]


# Every fault a validation's check can find, each one fixed sentence; a problem says one with the positions it is at, never the record's text.
ValidationFault = Literal[
    "a canonical leaf is not measured or not asked as a yes-or-no question",
    "an auxiliary question's text changed",
    "an auxiliary question's classes changed",
    "no tags",
    "a session the bundle did not issue",
    "a session in no error row of the section",
    "fewer distinct sessions in error than the floor",
    "fewer from Tune_random than the floor",
    "a clause the bundle did not propose",
]


# The four splits a loop freezes, and the three the loop scores before the sealed replay.
SplitName = Literal["random", "keyword", "val", "sealed"]


ScoredSplit = Literal["random", "keyword", "val"]


SPLITS: tuple[SplitName, ...] = ("random", "keyword", "val", "sealed")


SCORED_SPLITS: tuple[ScoredSplit, ...] = ("random", "keyword", "val")


# The outcome of the find section's round: a candidate accepted at the Val gate, one rejected at Tune or at Val, or no round played because the find section is frozen.
Outcome = Literal["accepted", "rejected", "frozen"]


# The gate's word on a candidate, and the self-test's three controls.
Verdict = Literal["accepted", "rejected"]


Control = Literal["same", "inverted", "lifted"]


# The sealed replay's word on the find section.
SealedWord = Literal["baseline", "inconclusive", "pass", "fail"]


# The error table's file name under a bundle, which every bundle lists.
ERROR_TABLE_FILE = "error_table.json"


class TuneReason(Reason):
    """Every reason one of the loop's records is refused for, each one fixed sentence said after the place: the contract's closed vocabulary, which a RuleError carries and nothing of the record."""

    LEAF_TWICE = "names a leaf twice"
    LEAF_NOT_FROZEN = "names a leaf outside the loop's vocabulary"
    NOT_APART = "names the overall, a leaf, or an auxiliary question named before"
    NOT_AN_AUXILIARY_CHOICE = "names no auxiliary question, or one named before"
    NOT_THE_FIND_CALLS = "names other runs than the find call's"
    NO_RUN = "lists no run"
    FILE_TWICE = "lists a file twice"
    NOT_BOTH_STRATA = "names no runs on both Tune strata"
    NO_MEASURED_ROW = "holds no row of a measured leaf"
    AP_LEAVES = "is not what the measured leaves' rows give"
    AP_COMB_FIGURES = "is not what the figures give"
    NOT_THE_SECTIONS_VIEW = "is not the section's one view, once"
    AP_COMB_MEAN = "is not the mean over the views"
    LEN_EXCESS = "is not what the characters give"
    NOT_THE_TWO_STRATA = "names other strata than random and keyword, each once"
    ANOTHER_SECTION = "scores another section"
    NO_POSITIVE = "has no positive, so no AP_comb"
    EXCESSES_DIFFER = "carry different length excesses across the strata"
    KL_VIEWS = "names another view than the section's or other strata than the two"
    KL_STRATUM_MEAN = "is not the mean over the view"
    KL_NEG_MEAN = "is not the mean over the strata"
    NOT_THE_FORMULAS = "is not what the formula gives"
    ONE_SECTION = "names other sections than find, the one"
    THREE_TEMPLATES = (
        "names other templates than the proposer, the trimmer and the merger"
    )
    NOT_ABSOLUTE = "is not an absolute resolved path"
    NOT_CANONICAL = "is not the canonical path under the root"
    THREE_SPLITS = "names other splits than random, keyword and val"
    SECTIONS_DIFFER = "are of different sections"
    NOT_THE_SCORES_DELTA = "is not the difference of the scores"
    NOT_THE_SPREADS_FLOOR = "is not what the section_run_spread gives"
    NOT_THE_DELTAS_CLEAR = "is not what the delta and the floor give"
    NOT_THE_BOOTSTRAPS_CLEAR = "is not what the probability and the bar give"
    NOT_THE_CHECKS_WORD = "is not what the two checks give"
    VALIDATED_FILE = "is not whether a validation file is named"
    INCUMBENT_VALIDATED = "claims a validation, which the incumbent never has"
    INCUMBENT_KL = "pays a KL penalty, which the incumbent never does"
    NOT_THE_SCORES_PICK = "is not the candidate the scores pick"
    NOT_THE_SCORES_ADVANCE = "is not what the scores give"
    FROZEN_PLAYS = "a frozen section plays no candidate"
    OPEN_SHORT = "an open section names its selection, its candidate, its Tune runs, its scores and its outcome"
    GATE_WITH_ADVANCE = (
        "a candidate that advanced has a gate verdict, one that did not has none"
    )
    NOT_THE_GATES_OUTCOME = "is not what the gate gives"
    ACCEPTED_INCUMBENT = (
        "is not the accepted candidate, which is the incumbent after its round"
    )
    NO_FIND_RUN = "lists no find run"
    NO_FIND_ROW = "hold no find row on every split"
    PICK_TWICE = "lists a round and section twice"
    STRATIFIED_MEAN = "is not the mean of the strata's AP_comb"
    NOT_THE_FIND_FIGURE = "is not the find section's stratified figure"
    HOLDS_WITH_A_PROBLEM = "holds and lists a problem"
    FAILS_WITHOUT_A_PROBLEM = "fails and lists no problem"
    VAL_RUNS_NOT_PINNED = "the verdict's incumbent Val runs are not the pinned ones"
    INCUMBENT_PINNED_ELSEWHERE = (
        "the verdict pins the incumbent's reading in another record than the log's"
    )
    BASELINE_PINNED_ELSEWHERE = (
        "the verdict pins the baseline's reading in another record than Round 0's"
    )
    INCUMBENT_READING_NOT_PINNED = "the verdict's incumbent Val reading is not the pinned record's, figure for figure"
    BASELINE_READING_NOT_ROUND0 = (
        "the verdict's baseline Val reading is not Round 0's, figure for figure"
    )
    MODELS_OR_REFUSALS = (
        "holds either the models compared or the refusals, not both and not neither"
    )
    REFUSED_TWICE = "names a refused shadow model twice"
    CHOSEN_WHERE_REFUSED = "names a chosen shadow model where every pair was refused"
    MODEL_TWICE = "names a shadow model twice"
    MODEL_NO_SCORE = "holds a shadow model with no score, so no choice is read"
    NOT_THE_SCORES_MODEL = "is not the shadow model the scores give"
    NO_MODEL_CHOSEN = "names no shadow model chosen"
    NOT_THE_THREE_CHECKS = "are not the three checks in order, each once"
    NOT_THE_CHECKS_BIT = "is not what the checks give"
    NO_ERROR_TABLE_ENTRY = "lists no entry for the error table"
    NO_BRIEF_ENTRY = "lists no entry for a brief of the section"


listed(TuneReason)


def distinct_names(names: list[str], place: tuple[int | str, ...]) -> None:
    """Refuse a leaf named twice at the place given; whether each name is the loop's is the loop's own check, where the record is read under it.

    Raises:
        RuleError: a name repeats.
    """

    if len(set(names)) != len(names):
        raise RuleError(place, TuneReason.LEAF_TWICE)

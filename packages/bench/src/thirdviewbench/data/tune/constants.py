"""Every locked number and name of the tune loop, as locked on 2026-12-27, in one block: the objective's weights, the penalties, the gate's floors, the bootstrap, the stopping rule, the sealed verdict, and the brief's tag rule."""

from typing import Literal

# The one view the audit records, the find call, and the find section of a question set it asks from: the keys of the tables the records keep by view and by section.
View = Literal["find"]
Section = Literal["find"]
FIND: Section = "find"
VIEWS: tuple[View, ...] = ("find",)
SECTIONS: tuple[Section, ...] = ("find",)
VIEWS_OF: dict[Section, tuple[View, ...]] = {"find": ("find",)}

# The name the records and the report key the find section's overall under; a reading keys its overall probability and truth by it. The leaves and the auxiliary questions are no constant: the loop freezes them from its baseline set at Round 0.
OVERALL = "pushback"

# The two Tune strata, each a units file of its own, and Val and Sealed, which the brief never sees.
Stratum = Literal["random", "keyword"]
STRATA: tuple[Stratum, ...] = ("random", "keyword")
TUNE_WEIGHT = 0.5

# AP_comb: the overall's weight and the measured leaves' weight.
OVERALL_WEIGHT = 0.70
LEAVES_WEIGHT = 0.30

# A leaf's positives in a split and what they earn: 0 unmeasured, 1 to 2 anecdotal, 3 or more measured, the measured list's floor.
MEASURED_POSITIVES = 3
Tag = Literal["unmeasured", "anecdotal", "measured"]
# The gate's word on a candidate, as the verdict records spell it.
Verdict = Literal["accepted", "rejected"]

# The threshold a leaf's precision and recall are reported at, and the brief's error table is read at.
REPORT_THRESHOLD = 0.5

# The soft length penalty, anchored to Round 0's characters, and no hard cap.
LAMBDA_LEN = 0.02

# The trust-region KL penalty on Tune negatives, the probabilities clipped before the Bernoulli KL, the incumbent charged 0.
LAMBDA_KL = 0.02
CLIP_LOW = 0.01
CLIP_HIGH = 0.99

# The Val gate: the floor under the acceptance delta, and the bootstrap's bar.
DELTA_FLOOR = 0.01
ACCEPT_PROBABILITY = 0.85

# The paired session-cluster bootstrap: whole Val sessions with replacement, under one seed; a resample with no positive is taken again, at most this many times per kept resample before the split is refused as too thin.
RESAMPLES = 2000
SEED = 20261227
RETAKE_FACTOR = 10

# The stopping rule, enforced by the log and never lifted.
MAX_CONSECUTIVE_REJECTIONS = 3
MAX_ROUNDS = 5

# The sealed verdict: the positives below which it is inconclusive, the margin over the baseline, the bootstrap's bar, and the most Val gain the sealed gain may fall short by.
# A measured leaf collapses when the baseline read it at or above the floor and the winner reads it below the collapse line.
SEALED_MIN_POSITIVES = 15
SEALED_MARGIN = 0.01
SEALED_PROBABILITY = 0.75
RETENTION_CAP = 0.12
LEAF_BASELINE_FLOOR = 0.20
LEAF_COLLAPSE = 0.05

# The Round-0 baseline's Val runs the find call lists, the runs it reads once switched, the third run a switched call adds, and the three 2-run pairings the find section's spread is then over, by run number.
BASELINE_RUNS = 2
TWO_RUNS = 2
SWITCHED_RUNS = 3
PAIRINGS = ((1, 2), (1, 3), (2, 3))

# A changed clause of a candidate carries this many distinct Tune session tags, this many of them from Tune_random.
TAG_SESSIONS = 2
TAG_RANDOM = 1

# The three checks a validation runs, in this order, each once: the record refuses any other list.
VALIDATION_CHECKS = (
    "canonical leaves active",
    "auxiliary texts kept",
    "changed places tagged",
)

# The hex characters an anonymized session id keeps.
SESSION_HASH_LENGTH = 12

# The one rule the shadow-model lock is chosen by, in words, and the lock's one statement: the one value each field carries, which the contracts close over.
SHADOW_RULE = (
    "the model with the higher find stratified Tune AP_comb, 0.5 Tune_random and 0.5 "
    "Tune_keyword; a tie goes to the first named"
)
STATEMENT = (
    "no question set edit, no round and no re-scoring of Val after this; the sealed set is "
    "read once, by the replay, under the operating thresholds here"
)

# The brief's three templates, by the name the pins record keys them under, and the fields the generator fills, which a template names as $field and must name at least one of.
Template = Literal["proposer", "trimmer", "merger"]
TEMPLATES: tuple[Template, ...] = ("proposer", "trimmer", "merger")
TEMPLATE_FIELDS = (
    "round",
    "section",
    "format",
    "suffix",
    "incumbent",
    "threshold",
    "leaves",
    "history",
    "error_table",
)

# The question set files' format, the library's own: the name the briefs say, and the suffix a path must carry before access.py reads the file through the library's loader.
QUESTION_SET_FORMAT = "YAML"
QUESTION_SET_SUFFIX = ".yaml"

# The places a figure is printed to; the records keep every figure whole.
PLACES = 4

"""The tune loop played end to end over a synthetic world, through whichever steps are given.

The world is hand-written in the audit's shape: the sets, the units files over disjoint sessions,
the audits per set and split, and the Candidate records. The plays are the locks and Round 0, a
round's bundle, validation, Tune selection and Val gate in the round's order, the freeze, the
trade-off, the lock, the sealed replay and the curve, and the refusals at the loop's edges.

A play runs its steps through a Play: the library's functions, whose refusal is a ValueError
opening with the step's own name, or the command tree's leaves, whose refusal is a SystemExit
opening with the leaf's path. Every refusal a play expects is matched from its opening, so one
play pins the refusal's form through both.
"""

import json
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, tzinfo
from functools import partial
from pathlib import Path
from typing import NamedTuple, Protocol, Self

import numpy as np
import pytest
from helpers.audit import QUESTIONS_FILE
from helpers.tune import (
    LEAVES,
    OVERALL_CHOICE,
    PROMPTS_SHA,
    SESSIONS,
    given,
    synthetic,
    uuid_of,
    write_audit,
    write_question_set,
    write_runs,
    write_units,
)

from thirdviewbench.contracts.tune.brief import Bundle, ErrorTable, Validation
from thirdviewbench.contracts.tune.gate import GateVerdict, Selection, SelfTest
from thirdviewbench.contracts.tune.locks import Lock, Locks, Shadow
from thirdviewbench.contracts.tune.loop import Round0
from thirdviewbench.contracts.tune.replay import Replay
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.data.tune import commands
from thirdviewbench.data.tune.ap import average_precision
from thirdviewbench.data.tune.constants import (
    FIND,
    LAMBDA_KL,
    OVERALL,
    QUESTION_SET_SUFFIX,
    RESAMPLES,
    SEED,
    STRATA,
    VIEWS,
)
from thirdviewbench.data.tune.loop import read_loop
from thirdviewbench.data.tune.reading import Reading, inverted, lifted, with_probability
from thirdviewbench.data.tune.round.brief import SHIPPED_TEMPLATES
from thirdviewbench.data.tune.util import read_lines, read_record, sha256_of

# The splits, each its own units file over its own sessions, by size.
SIZES = {"random": 48, "keyword": 40, "val": 64, "sealed": 80}
SPLIT_SESSIONS = {
    split: tuple(uuid_of(f"{split}-{session}") for session in SESSIONS)
    for split in SIZES
}

# The question texts' characters; better and the sets after it are 10 percent longer.
CHARS: dict[str, int] = {FIND: 1000}
LONGER: dict[str, int] = {FIND: 1100}
LONG_SETS = ("better", "best", "worse2")

# The seed each split's baseline readings are taken from.
SEEDS = {"random": 10, "keyword": 20, "val": 30, "sealed": 40}

# The models the shadow runs' calls name, by the name the locks are given.
SHADOW_MODELS = {"haiku": "example-haiku", "carbon": "example-carbon"}

# The text better gives the too_long question, which best and worse2 keep.
TOO_LONG = "Is the block too long for reader 1?"

# The refusal every step after the lock ends on, after the lock's path.
LOCKED = "the loop is locked; no round is played"


class Steps(Protocol):
    """The fifteen steps as a play calls them, by the library's names with the library's keywords: the commands module itself, or a stand-in that spells each as the tree's argv."""

    @property
    def locks(self) -> Callable[..., None]: ...

    @property
    def round0(self) -> Callable[..., None]: ...

    @property
    def shadow(self) -> Callable[..., None]: ...

    @property
    def selftest(self) -> Callable[..., None]: ...

    @property
    def select(self) -> Callable[..., None]: ...

    @property
    def validate(self) -> Callable[..., None]: ...

    @property
    def gate(self) -> Callable[..., None]: ...

    @property
    def rounds_append(self) -> Callable[..., None]: ...

    @property
    def rounds_status(self) -> Callable[..., None]: ...

    @property
    def rounds_verify(self) -> Callable[..., None]: ...

    @property
    def tradeoff(self) -> Callable[..., None]: ...

    @property
    def lock(self) -> Callable[..., None]: ...

    @property
    def replay(self) -> Callable[..., None]: ...

    @property
    def brief(self) -> Callable[..., None]: ...

    @property
    def curve(self) -> Callable[..., None]: ...


class Play(NamedTuple):
    """How a play runs: through which steps, what a refusal is raised as, and the line a step's refusal opens with, which the functions spell `<step>: ` and the tree `audit tune <phase> <step>: `."""

    steps: Steps
    refusal: type[BaseException]
    opening: Callable[[str], str]


class Frozen(datetime):
    """The clock stopped at one instant, so two plays stamp their records alike."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        """The one instant, in the zone asked for."""

        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


def records_under(folder: Path) -> dict[str, bytes]:
    """Every file under the folder by its relative path, byte for byte."""

    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


# The steps as the library's own functions: a refusal is the ValueError a step raises under its own name. Built from Play, so it sits below it rather than in the block after the imports.
FUNCTIONS = Play(commands, ValueError, lambda step: f"{step}: ")


def refused(
    play: Play, step: str, reason: str
) -> AbstractContextManager[pytest.ExceptionInfo[BaseException]]:
    """A refusal of the step under this play: its kind, one line opening as the play opens one, the reason somewhere after it on that line."""

    return pytest.raises(
        play.refusal, match=f"^{re.escape(play.opening(step))}.*{reason}"
    )


def question_sets(
    root: Path, leaves: Sequence[str] = LEAVES
) -> dict[str, tuple[Path, str]]:
    """The baseline and four candidates over the leaves given, each its path and sha256.

    better changes a question off the baseline, best another off better, worse2 a third off best,
    and worse one off the baseline.
    """

    sets = root / "sets"
    named: dict[str, dict[str, str]] = {
        "baseline": {},
        "better": {"find__questions__too_long": TOO_LONG},
        "best": {
            "find__questions__too_long": TOO_LONG,
            "find__questions__said_twice": "Does reader 1 say it twice?",
        },
        "worse2": {
            "find__questions__too_long": TOO_LONG,
            "find__questions__said_twice": "Does reader 1 say it twice?",
            "find__questions__too_dense": "Is it dense?",
        },
        "worse": {"find__questions__too_dense": "Is it dense?"},
    }

    return {
        name: (
            sets / f"{name}{QUESTION_SET_SUFFIX}",
            write_question_set(
                sets / f"{name}{QUESTION_SET_SUFFIX}",
                leaves=leaves,
                overall=OVERALL_CHOICE,
                **changes,
            ),
        )
        for name, changes in named.items()
    }


def baseline_reading(split: str, leaves: Sequence[str] = LEAVES) -> Reading:
    """The baseline's reading on a split over the leaves given, the same in every run, so the find call reads run 1."""

    return synthetic(
        SEEDS[split], units=SIZES[split], sessions=SPLIT_SESSIONS[split], leaves=leaves
    )


def dimmed(reading: Reading, factor: float) -> Reading:
    """The reading with every negative's overall scaled by the factor: a changed trust region, so a KL penalty against the undimmed."""

    overall = reading.probability[OVERALL].copy()
    negatives = ~reading.truth[OVERALL]
    overall[negatives] = overall[negatives] * factor

    return with_probability(reading, {**reading.probability, OVERALL: overall})


def half_lifted(reading: Reading, amount: float) -> Reading:
    """The reading with every other positive's overall lifted over the highest negative's: a candidate better than the baseline with room above it."""

    overall = reading.probability[OVERALL].copy()
    positives = np.flatnonzero(reading.truth[OVERALL])[::2]
    highest_negative = float(overall[~reading.truth[OVERALL]].max())
    overall[positives] = np.maximum(
        overall[positives], min(1.0, highest_negative + amount)
    )

    return with_probability(reading, {**reading.probability, OVERALL: overall})


def leaves_lifted(reading: Reading, amount: float) -> Reading:
    """The reading with every leaf's positives set `amount` over that leaf's highest negative, capped at 1: the leaves' share of AP_comb at its ceiling."""

    probability = dict(reading.probability)
    for question in reading.questions[1:]:
        figures = probability[question].copy()
        positive = reading.truth[question]
        if positive.any() and (~positive).any():
            floor = min(1.0, float(figures[~positive].max()) + amount)
            figures[positive] = np.maximum(figures[positive], floor)
        probability[question] = figures

    return with_probability(reading, probability)


def transformed(reading: Reading, variant: str) -> Reading:
    """A variant's reading from the baseline's.

    better lifts every other positive's overall and dims the negatives, so it pays a KL penalty
    and leaves room above it; best lifts every positive's overall and every leaf's over the same
    dimmed negatives, so it beats better with no KL against it; carbon lifts the overall; the
    rest invert the reading.
    """

    by_variant = {
        "baseline": lambda: reading,
        "better": lambda: half_lifted(dimmed(reading, 0.8), 0.3),
        "best": lambda: leaves_lifted(lifted(dimmed(reading, 0.8), 0.3), 0.3),
        "carbon": lambda: lifted(dimmed(reading, 0.8), 0.3),
    }

    return by_variant.get(variant, lambda: inverted(reading))()


def runs_of(
    root: Path,
    name: str,
    split: str,
    source: tuple[Path, str],
    units: Path,
    variant: str | None = None,
    model: str = "example-model",
    leaves: Sequence[str] = LEAVES,
) -> Path:
    """A question set's audits on a split under the model given, and the Runs record over them, the readings over the leaves given.

    The baseline has 3 runs written on every split and lists 2 on the scored splits, as the
    policy's Val list and the plan's Tune pairs do, 1 on Sealed; every other set has 2 written and
    lists the policy's 1; the readings are the variant's, the set's own name without one.
    """

    _, sha = source
    variant = variant or name
    folder = root / "audit" / f"{name}-{variant}-{model}" / split
    baseline = name == "baseline"
    records = []
    for run in range(1, (3 if baseline else 2) + 1):
        reading = transformed(baseline_reading(split, leaves), variant)
        chars = LONGER if name in LONG_SETS else CHARS
        records.append(
            write_audit(
                folder / f"run-{run}",
                reading=reading,
                sha=sha,
                chars=chars,
                units=units,
                model=model,
            )
        )

    listed = 2 if baseline and split != "sealed" else 1

    return write_runs(folder / "runs.json", units, records[:listed])


def under_other_prompts(runs: Path, name: str) -> Path:
    """The Runs record's runs copied beside their folder under `name`, every records and counts file naming another prompts file by hash, and a Runs record over the copies: the same readings asked under another prompts file."""

    record = json.loads(runs.read_text(encoding="utf-8"))
    folder = runs.parent.parent / name
    copies = []
    for listed in record["records"][FIND]:
        source = Path(listed) if Path(listed).is_absolute() else runs.parent / listed
        copy = folder / source.parent.name / source.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        for file in source.parent.iterdir():
            text = file.read_text(encoding="utf-8")
            assert PROMPTS_SHA in text, file.name
            (copy.parent / file.name).write_text(
                text.replace(PROMPTS_SHA, "f" * 64), encoding="utf-8"
            )
        copies.append(copy)
    units = Path(record["units"])
    if not units.is_absolute():
        units = runs.parent / units

    return write_runs(folder / "runs.json", units, copies)


def candidate_record(
    root: Path,
    name: str,
    questions: Path,
    runs: dict[str, Path],
    shadow: tuple[str, dict[str, Path]] | None = None,
) -> Path:
    """A Candidate record with absolute paths, its shadow runs under the model named when given."""

    path = root / f"{name}.json"
    content = {
        "name": name,
        "questions": str(questions),
        "tune": {"random": str(runs["random"]), "keyword": str(runs["keyword"])},
        "val": str(runs["val"]),
    }
    if shadow is not None:
        model, paths = shadow
        content["shadow"] = {
            "model": model,
            "tune": {stratum: str(paths[stratum]) for stratum in STRATA},
        }
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    return path


def world(root: Path, leaves: Sequence[str] = LEAVES) -> dict:
    """Everything the steps read, under a folder named like no held-out split, over the leaves given.

    The sets, the units files over disjoint sessions, the audits per set and split, the
    shadow-model Tune runs, better's shadow runs under carbon, and the Candidate records.
    """

    sets = question_sets(root, leaves)
    units = {}
    for split, size in SIZES.items():
        reading = synthetic(
            1, units=size, sessions=SPLIT_SESSIONS[split], leaves=leaves
        )
        units[split] = root / "units" / f"{split}-units.jsonl"
        write_units(units[split], reading.truth, reading.sessions, reading.uuids)

    runs = {
        name: {
            split: runs_of(root, name, split, source, units[split], leaves=leaves)
            for split in SIZES
        }
        for name, source in sets.items()
    }
    shadows = {
        name: {
            stratum: runs_of(
                root,
                "baseline",
                stratum,
                sets["baseline"],
                units[stratum],
                name,
                model,
                leaves,
            )
            for stratum in STRATA
        }
        for name, model in SHADOW_MODELS.items()
    }
    better_shadow: dict[str, Path] = {
        stratum: runs_of(
            root,
            "better",
            stratum,
            sets["better"],
            units[stratum],
            "better",
            SHADOW_MODELS["carbon"],
            leaves,
        )
        for stratum in STRATA
    }
    candidates = {
        name: candidate_record(
            root,
            name,
            source[0],
            runs[name],
            ("carbon", better_shadow) if name == "better" else None,
        )
        for name, source in sets.items()
    }
    candidates["better-haiku"] = candidate_record(
        root,
        "better-haiku",
        sets["better"][0],
        runs["better"],
        ("haiku", better_shadow),
    )
    candidates["better-plain"] = candidate_record(
        root, "better-plain", sets["better"][0], runs["better"]
    )
    doubled_runs = json.loads(runs["better"]["random"].read_text(encoding="utf-8"))
    doubled_runs["records"][FIND].append(
        doubled_runs["records"][FIND][0].replace("run-1", "run-2")
    )
    doubled = runs["better"]["random"].with_name("doubled.json")
    doubled.write_text(json.dumps(doubled_runs), encoding="utf-8")
    candidates["better-doubled"] = candidate_record(
        root, "better-doubled", sets["better"][0], {**runs["better"], "random": doubled}
    )
    refusals = {}
    for name in SHADOW_MODELS:
        refusals[name] = root / "refused" / f"{name}.txt"
        refusals[name].parent.mkdir(parents=True, exist_ok=True)
        refusals[name].write_text(
            f"{name}: the chat route fenced the JSON; no run\n", encoding="utf-8"
        )

    return {
        "sets": sets,
        "units": units,
        "runs": runs,
        "shadows": shadows,
        "refusals": refusals,
        "candidates": candidates,
    }


def round0_kwargs(built: dict, loop_root: Path, val: Path | None = None) -> dict:
    """The round0 step's arguments over a world, the Val runs the baseline's unless given."""

    return {
        "root": loop_root,
        "baseline": built["sets"]["baseline"][0],
        "val": val or built["runs"]["baseline"]["val"],
        "sealed_units": built["units"]["sealed"],
        "template": [
            f"{name}={SHIPPED_TEMPLATES / f'{name}.md'}"
            for name in ("proposer", "trimmer", "merger")
        ],
    }


def pair(paths: dict[str, Path]) -> list[str]:
    """A run pair as the locks step takes one: random=PATH keyword=PATH."""

    return [f"{stratum}={paths[stratum]}" for stratum in STRATA]


def shadow_pairs(built: dict) -> list[list[str]]:
    """The two shadow pairs as the locks and the shadow steps take them: haiku then carbon, each its name then its pair."""

    return [
        ["haiku", *pair(built["shadows"]["haiku"])],
        ["carbon", *pair(built["shadows"]["carbon"])],
    ]


def refusals_of(built: dict) -> list[str]:
    """The two shadow models' refusals as the locks take them, NAME=FILE each."""

    return [f"{name}={path}" for name, path in built["refusals"].items()]


def locks_kwargs(loop_root: Path, built: dict, shadows: bool = True) -> dict:
    """The locks step's arguments over a world under the root: the baseline's Tune runs and the shadow pairs, haiku then carbon, or their refusals."""

    return {
        "root": loop_root,
        "baseline": built["sets"]["baseline"][0],
        "tune": pair(built["runs"]["baseline"]),
        "shadow": shadow_pairs(built) if shadows else [],
        "shadow_refused": [] if shadows else refusals_of(built),
    }


def round_zero(play: Play, root: Path) -> tuple[dict, Path, Path]:
    """The world built, the locks made and Round 0 run under root/loop: the world, the loop's root, and the loop record's path."""

    built = world(root)
    loop_root = root / "loop"
    play.steps.locks(**locks_kwargs(loop_root, built))
    play.steps.round0(**round0_kwargs(built, loop_root))

    return built, loop_root, loop_root / "loop.json"


def select(
    play: Play, loop: Path, built: dict, incumbent: str, candidates: list[str]
) -> None:
    """One Tune selection at the round's place."""

    play.steps.select(
        loop=loop,
        incumbent=built["candidates"][incumbent],
        candidate=[built["candidates"][name] for name in candidates],
    )


def gate(play: Play, loop: Path, built: dict, incumbent: str, candidate: str) -> None:
    """One Val gate at the round's place."""

    play.steps.gate(
        loop=loop,
        incumbent=built["candidates"][incumbent],
        candidate=built["candidates"][candidate],
    )


def selftest(play: Play, loop: Path, built: dict, amount: str | None = None) -> None:
    """One self-test on the baseline's Round-0 Val runs, at the step's own amount unless one is given."""

    named = {} if amount is None else {"amount": amount}
    play.steps.selftest(loop=loop, val=built["runs"]["baseline"]["val"], **named)


def brief(play: Play, loop: Path, built: dict, out: Path, incumbent: str) -> None:
    """The round's bundle for the named incumbent, at the step's own threshold."""

    salt = out / "salt.txt"
    salt.write_text("example-salt\n", encoding="utf-8")
    play.steps.brief(
        loop=loop,
        incumbent=built["candidates"][incumbent],
        salt_file=salt,
        questions=QUESTIONS_FILE,
    )


def validate(
    play: Play,
    loop: Path,
    built: dict,
    loop_root: Path,
    number: int,
    names: tuple[str, str],
    places: tuple[str, ...],
) -> Path:
    """One validation attempt of a candidate for the round against the named baseline.

    Every named place is tagged with the first session in error per stratum, an empty support
    when no place is named; the attempt's path is returned.
    """

    baseline, candidate = names
    bundle_dir = loop_root / "rounds" / str(number) / "bundle"
    table = read_record(ErrorTable, given(bundle_dir / "error_table.json"))
    in_error = {"random": set(), "keyword": set()}
    for row in table.rows:
        for entry in [*row.false, *row.missed]:
            in_error[entry.stratum].add(entry.session)
    support = [
        {"session": min(in_error[stratum]), "stratum": stratum}
        for stratum in ("random", "keyword")
    ]
    tags = loop_root.parent / f"tags-{number}-{candidate}.json"
    tags.write_text(
        json.dumps({"clauses": dict.fromkeys(places, support)}), encoding="utf-8"
    )
    play.steps.validate(
        loop=loop,
        baseline=built["sets"][baseline][0],
        candidate=built["sets"][candidate][0],
        tags=tags,
    )
    sha = built["sets"][candidate][1]
    attempts = sorted(
        (loop_root / "rounds" / str(number) / FIND / "validations").glob(
            f"{sha}-*.json"
        ),
        key=lambda path: int(path.stem.rsplit("-", 1)[1]),
    )

    return attempts[-1]


def validated(play: Play, loop: Path, built: dict, loop_root: Path) -> Path:
    """Round 1's validation of better, the passing attempt's path returned.

    An attempt without support fails and is kept, the next with support passes and is kept beside
    it, a third is refused by the passing one; the bundle is round 1's, the find call has an
    error row, and no raw session id or loop path reached the bundle.
    """

    failed = validate(play, loop, built, loop_root, 1, ("baseline", "better"), ())
    assert failed.name.endswith("-1.json")
    assert not read_record(Validation, given(failed)).valid

    path = validate(
        play,
        loop,
        built,
        loop_root,
        1,
        ("baseline", "better"),
        ("find.questions.too_long",),
    )
    assert path.name.endswith("-2.json")
    validation = read_record(Validation, given(path))
    assert validation.valid
    assert validation.round == 1
    assert validation.section == FIND
    bundle_dir = loop_root / "rounds" / "1" / "bundle"
    assert validation.bundle.path == str(bundle_dir / "bundle.json")
    with refused(play, "validate", "validation attempt 2: already passes"):
        validate(
            play,
            loop,
            built,
            loop_root,
            1,
            ("baseline", "better"),
            ("find.questions.too_long",),
        )

    bundle = read_record(Bundle, given(bundle_dir / "bundle.json"))
    table = read_record(ErrorTable, given(bundle_dir / "error_table.json"))
    assert bundle.round == 1
    assert {row.view for row in table.rows} == set(VIEWS)
    written = "".join(
        file.read_text(encoding="utf-8")
        for file in bundle_dir.rglob("*")
        if file.is_file()
    )
    assert uuid_of(f"random-{SESSIONS[0]}") not in written
    assert str(loop_root / "round0.json") not in written

    return path


def tune_side_locks(play: Play, loop_root: Path, built: dict) -> None:
    """The locks before Round 0, then written once.

    Refused by file are a shadow under the baseline's own models, a shadow pair whose strata
    name different models, and a units file given as a Runs record; written, the shadow model is
    carbon since its runs read better than haiku's; Round 0 before the locks is refused.
    """

    with refused(play, "round0", "no locks; locks writes them before Round 0"):
        play.steps.round0(**round0_kwargs(built, loop_root))

    kwargs = locks_kwargs(loop_root, built)
    with refused(play, "locks", "its calls name the baseline's own models"):
        play.steps.locks(
            **{**kwargs, "shadow": [["own", *pair(built["runs"]["baseline"])]]}
        )
    mixed = [
        "mixed",
        f"random={built['shadows']['haiku']['random']}",
        f"keyword={built['shadows']['carbon']['keyword']}",
    ]
    with refused(
        play,
        "locks",
        "--shadow mixed: its calls name other models on Tune_random than on Tune_keyword; one pair is under one model",
    ):
        play.steps.locks(**{**kwargs, "shadow": [mixed]})
    units_as_runs = [f"random={built['units']['random']}", kwargs["tune"][1]]
    with refused(
        play,
        "locks",
        r"units.jsonl: a record is a .json file, which this is not",
    ):
        play.steps.locks(**{**kwargs, "tune": units_as_runs})

    other_haiku = {
        stratum: under_other_prompts(
            built["shadows"]["haiku"][stratum], f"haiku-other-{stratum}"
        )
        for stratum in STRATA
    }
    with refused(
        play,
        "locks",
        "--shadow 1: asked under another prompts file than the baseline's own pair",
    ) as refusal:
        play.steps.locks(
            **{**kwargs, "shadow": [["haiku", *pair(other_haiku)], kwargs["shadow"][1]]}
        )
    assert "f" * 64 not in str(refusal.value)

    play.steps.locks(**kwargs)
    locks = read_record(Locks, given(loop_root / "locks.json"))
    assert locks.root == str(loop_root.resolve())
    assert [Path(record.path) for record in locks.tune.values()] == [
        built["runs"]["baseline"][stratum] for stratum in STRATA
    ]
    assert locks.shadow.chosen == "carbon"
    assert [model.name for model in locks.shadow.models] == ["haiku", "carbon"]
    haiku, carbon = locks.shadow.models
    assert carbon.requested_models == [SHADOW_MODELS["carbon"]]
    assert haiku.score is not None and carbon.score is not None
    assert carbon.score > haiku.score
    with refused(play, "locks", "the locks record is already there"):
        play.steps.locks(**kwargs)


def first_round_select(
    play: Play, loop: Path, built: dict, loop_root: Path, out: Path
) -> Path:
    """Round 1 up to the selection, the passing validation's path returned.

    The bundle, better validated then selected with its carbon shadow runs listed; refused by
    presence or by file: a second bundle, a selection with a candidate not yet validated, whose
    attempts all fail or whose shadow runs are under another model, a second selection, and a
    validation once the selection is fixed.
    """

    brief(play, loop, built, out, "baseline")
    with refused(play, "brief", "round 1's bundle is already there"):
        brief(play, loop, built, out, "baseline")

    with refused(
        play,
        "select",
        "better.json: no find validation for round 1; validate writes it",
    ):
        select(play, loop, built, "baseline", ["better"])

    passing = validated(play, loop, built, loop_root)
    with refused(
        play, "select", "2 find runs listed where the reading is the mean of 1"
    ):
        select(play, loop, built, "baseline", ["better-doubled"])
    validate(play, loop, built, loop_root, 1, ("baseline", "worse"), ())
    with refused(
        play,
        "select",
        r"worse.json: none of its 1 find validation attempt\(s\) for round 1 passes",
    ):
        select(play, loop, built, "baseline", ["better", "worse"])
    with refused(
        play, "select", "names shadow runs under another model than the locked one"
    ):
        select(play, loop, built, "baseline", ["better-haiku"])

    root = built["candidates"]["baseline"].parent
    other_tune = candidate_record(
        root,
        "better-other-tune",
        built["sets"]["better"][0],
        {
            **{
                stratum: under_other_prompts(
                    built["runs"]["better"][stratum], f"better-other-{stratum}"
                )
                for stratum in STRATA
            },
            "val": built["runs"]["better"]["val"],
        },
    )
    with refused(
        play, "select", "kl: readings of find asked under different prompts files"
    ) as refusal:
        play.steps.select(
            loop=loop, incumbent=built["candidates"]["baseline"], candidate=[other_tune]
        )
    assert "f" * 64 not in str(refusal.value)

    select(play, loop, built, "baseline", ["better"])
    with refused(play, "select", "round 1's find selection is already there"):
        select(play, loop, built, "baseline", ["better"])
    with refused(
        play,
        "validate",
        "find selection is already there; a validation is made before it",
    ):
        validate(play, loop, built, loop_root, 1, ("baseline", "worse"), ())

    selection = read_record(
        Selection, given(loop_root / "rounds" / "1" / FIND / "selection.json")
    )
    assert selection.picked.name == "better"
    assert selection.advances
    assert selection.candidates[0].validated
    assert selection.candidates[0].validation is not None
    assert selection.candidates[0].validation.path == str(passing)
    assert not selection.incumbent.validated
    assert selection.incumbent.tune.kl.value == 0
    assert selection.candidates[0].tune.strata["random"].len_excess == pytest.approx(
        0.1
    )
    assert selection.candidates[0].tune.kl.value > 0
    assert selection.candidates[0].runs["random"][FIND][0].records.sha256
    assert selection.candidates[0].shadow_runs is not None
    assert set(selection.candidates[0].shadow_runs) == set(STRATA)
    assert selection.candidates[0].shadow_runs["random"][FIND][0].records.path
    assert selection.incumbent.shadow_runs is None

    return passing


def first_round_gate(
    play: Play, loop: Path, built: dict, loop_root: Path, passing: Path
) -> None:
    """Round 1 from the gate.

    A gate on a file the selection did not pick is refused, better is accepted with the
    incumbent's and the baseline's readings pinned in Round 0's record, a second gate is refused,
    and the appended round holds better to its score without the KL term it paid.
    """

    selection = read_record(
        Selection, given(loop_root / "rounds" / "1" / FIND / "selection.json")
    )
    with refused(
        play, "gate", "selection.json: the selection picked another candidate"
    ):
        gate(play, loop, built, "baseline", "worse")

    other_val = candidate_record(
        built["candidates"]["baseline"].parent,
        "better-other-val",
        built["sets"]["better"][0],
        {
            **{stratum: built["runs"]["better"][stratum] for stratum in STRATA},
            "val": under_other_prompts(
                built["runs"]["better"]["val"], "better-val-other"
            ),
        },
    )
    with refused(
        play, "gate", "gate find: readings of find asked under different prompts files"
    ) as refusal:
        play.steps.gate(
            loop=loop, incumbent=built["candidates"]["baseline"], candidate=other_val
        )
    assert "f" * 64 not in str(refusal.value)

    gate(play, loop, built, "baseline", "better")
    verdict = read_record(
        GateVerdict, given(loop_root / "rounds" / "1" / FIND / "gate.json")
    )
    frozen = read_loop(given(loop_root / "loop.json"))
    assert verdict.reading.verdict == "accepted"
    assert verdict.reading.bootstrap.resamples == RESAMPLES
    assert verdict.reading.bootstrap.seed == SEED
    assert verdict.candidate.name == built["sets"]["better"][0].stem
    assert verdict.validation.path == str(passing)
    assert verdict.incumbent_runs == frozen.runs["val"]
    assert verdict.incumbent_pinned == frozen.round0
    assert verdict.baseline_pinned == frozen.round0
    assert verdict.reading.incumbent_val == verdict.reading.baseline_val
    with refused(play, "gate", "round 1's find gate is already there"):
        gate(play, loop, built, "baseline", "better")

    play.steps.rounds_append(loop=loop)
    played = read_lines(RoundRecord, given(loop_root / "rounds.jsonl"))[0].sections[
        FIND
    ]
    assert played.outcome == "accepted"
    assert played.candidate_shadow_runs == selection.candidates[0].shadow_runs
    assert played.candidate_tune_score is not None
    assert played.incumbent_after_tune_score is not None
    assert played.incumbent_after_tune_score == pytest.approx(
        played.candidate_tune_score + LAMBDA_KL * selection.candidates[0].tune.kl.value
    )
    assert played.incumbent_after_tune_score > played.candidate_tune_score


def second_round(
    play: Play, loop: Path, built: dict, loop_root: Path, out: Path
) -> None:
    """Round 2, against the winner that paid a KL penalty.

    Its own runs as incumbent score without the penalty and match the log's pin, so the selection
    runs; best, derived from better, is validated, selected and accepted, its verdict pinning the
    incumbent's reading in round 1's gate record, figure for figure. A replacement Tune run for
    the incumbent is refused.
    """

    content = json.loads(built["candidates"]["better"].read_text(encoding="utf-8"))
    runs = json.loads(Path(content["tune"]["random"]).read_text(encoding="utf-8"))
    runs["records"][FIND] = [
        path.replace("run-1", "run-2") for path in runs["records"][FIND]
    ]
    replaced = Path(content["tune"]["random"]).with_name("replaced.json")
    replaced.write_text(json.dumps(runs), encoding="utf-8")
    swapped = out / "swapped.json"
    swapped.write_text(
        json.dumps({**content, "tune": {**content["tune"], "random": str(replaced)}}),
        encoding="utf-8",
    )
    brief(play, loop, built, out, "better")
    validate(
        play,
        loop,
        built,
        loop_root,
        2,
        ("better", "best"),
        ("find.questions.said_twice",),
    )
    with refused(play, "select", "not the incumbent's logged Tune_random runs"):
        play.steps.select(
            loop=loop, incumbent=swapped, candidate=[built["candidates"]["best"]]
        )

    select(play, loop, built, "better", ["best"])
    selection = read_record(
        Selection, given(loop_root / "rounds" / "2" / FIND / "selection.json")
    )
    first = read_lines(RoundRecord, given(loop_root / "rounds.jsonl"))[0].sections[FIND]
    assert selection.incumbent.tune.kl.value == 0
    assert selection.incumbent.tune.score == pytest.approx(
        first.incumbent_after_tune_score
    )
    assert selection.candidates[0].tune.kl.value == pytest.approx(0.0)
    assert selection.advances

    gate(play, loop, built, "better", "best")
    verdict = read_record(
        GateVerdict, given(loop_root / "rounds" / "2" / FIND / "gate.json")
    )
    first_gate = read_record(
        GateVerdict, given(loop_root / "rounds" / "1" / FIND / "gate.json")
    )
    assert verdict.reading.verdict == "accepted"
    assert verdict.incumbent_pinned.path == str(
        loop_root / "rounds" / "1" / FIND / "gate.json"
    )
    assert verdict.reading.incumbent_val == first_gate.reading.candidate_val
    assert verdict.incumbent_runs == first_gate.candidate_runs
    assert verdict.baseline_pinned == read_loop(given(loop_root / "loop.json")).round0
    play.steps.rounds_append(loop=loop)
    second = read_lines(RoundRecord, given(loop_root / "rounds.jsonl"))[1].sections[
        FIND
    ]
    assert second.outcome == "accepted"
    assert second.incumbent_after.name == "best"


def freeze(play: Play, loop: Path, built: dict, loop_root: Path, out: Path) -> None:
    """Rounds 3 to 5, each with its own bundle and validation.

    worse2, derived from best, loses every time, so the section freezes after its third straight
    loss; a gate under a selection that advances nothing, a bundle at a threshold that is not a
    number, the sixth round and a late brief are refused.
    """

    salt = out / "salt.txt"
    salt.write_text("example-salt\n", encoding="utf-8")
    with refused(play, "brief", "--threshold nan: not a probability"):
        play.steps.brief(
            loop=loop,
            incumbent=built["candidates"]["best"],
            salt_file=salt,
            threshold="nan",
            questions=QUESTIONS_FILE,
        )

    for number in (3, 4, 5):
        brief(play, loop, built, out, "best")
        validate(
            play,
            loop,
            built,
            loop_root,
            number,
            ("best", "worse2"),
            ("find.questions.too_dense",),
        )
        select(play, loop, built, "best", ["worse2"])
        if number == 3:
            with refused(
                play,
                "gate",
                "the selection advances no candidate; the round is rejected",
            ):
                gate(play, loop, built, "best", "worse2")

        play.steps.rounds_append(loop=loop)

    play.steps.rounds_status(loop=loop)
    play.steps.rounds_verify(loop=loop)
    with refused(play, "rounds append", "the section is frozen"):
        play.steps.rounds_append(loop=loop)
    with refused(play, "select", "find is frozen"):
        select(play, loop, built, "best", ["worse2"])
    with refused(play, "brief", "the section is frozen: the loop is over, no brief"):
        brief(play, loop, built, out, "best")


def frozen_and_locked(root: Path) -> tuple[dict, Path, Path]:
    """The whole loop up to its lock under root/loop, the replay not yet run: the world, the loop's root and the loop record's path."""

    built = world(root)
    loop_root = root / "loop"
    loop = loop_root / "loop.json"
    out = root / "out"
    out.mkdir()
    FUNCTIONS.steps.locks(**locks_kwargs(loop_root, built))
    FUNCTIONS.steps.round0(**round0_kwargs(built, loop_root))
    selftest(FUNCTIONS, loop, built)
    first_round_gate(
        FUNCTIONS,
        loop,
        built,
        loop_root,
        first_round_select(FUNCTIONS, loop, built, loop_root, out),
    )
    second_round(FUNCTIONS, loop, built, loop_root, out)
    freeze(FUNCTIONS, loop, built, loop_root, out)
    FUNCTIONS.steps.tradeoff(loop=loop, candidate=built["candidates"]["best"])
    FUNCTIONS.steps.lock(loop=loop, operating_threshold="0.5")

    return built, loop_root, loop


def replay_refuses_another_prompts_file(
    play: Play, loop: Path, built: dict, out: Path, picks: list[dict]
) -> None:
    """The replay refuses Sealed runs asked under another prompts file than the loop's pinned Val runs, by the record's field and never the hash.

    One pick under another file first; then every Sealed run under one other file, which agree
    with each other and would otherwise meet the pinned Val gain.
    """

    other = {
        name: under_other_prompts(built["runs"][name]["sealed"], f"{name}-sealed-other")
        for name in ("baseline", "better", "best", "worse2")
    }
    mixed = [dict(pick) for pick in picks]
    mixed[1]["runs"] = str(other["best"])
    other_sealed = out / "sealed-runs-other.json"
    other_sealed.write_text(
        json.dumps(
            {"baseline": str(built["runs"]["baseline"]["sealed"]), "picks": mixed}
        ),
        encoding="utf-8",
    )
    with refused(
        play, "replay", "asked under another prompts file than the loop's Val runs"
    ) as refusal:
        play.steps.replay(loop=loop, sealed=other_sealed, questions=QUESTIONS_FILE)
    assert "picks" in str(refusal.value) and "f" * 64 not in str(refusal.value)

    all_other = [dict(pick) for pick in picks]
    for pick, name in zip(
        all_other, ("better", "best", "worse2", "worse2", "worse2"), strict=True
    ):
        pick["runs"] = str(other[name])
    other_sealed.write_text(
        json.dumps({"baseline": str(other["baseline"]), "picks": all_other}),
        encoding="utf-8",
    )
    with refused(
        play, "replay", "asked under another prompts file than the loop's Val runs"
    ) as refusal:
        play.steps.replay(loop=loop, sealed=other_sealed, questions=QUESTIONS_FILE)
    assert "baseline" in str(refusal.value) and "f" * 64 not in str(refusal.value)


def lock_and_replay(
    play: Play, loop: Path, built: dict, loop_root: Path, out: Path
) -> None:
    """The trade-off is read for the frozen winner over its logged runs, the lock refuses a non-number and is written once, and the replay passes the winner and is written once."""

    with refused(play, "tradeoff", "is not the log's incumbent"):
        play.steps.tradeoff(loop=loop, candidate=built["candidates"]["better"])

    play.steps.tradeoff(loop=loop, candidate=built["candidates"]["best"])
    with refused(play, "tradeoff", "the find trade-off is already there"):
        play.steps.tradeoff(loop=loop, candidate=built["candidates"]["best"])

    with refused(play, "lock", "not a probability"):
        play.steps.lock(loop=loop, operating_threshold="nan")

    play.steps.lock(loop=loop, operating_threshold="0.5")
    locked = read_record(Lock, given(loop_root / "lock.json"))
    assert locked.sections[FIND].winner.name == "best"
    assert locked.sections[FIND].winner_round == 2
    assert locked.sections[FIND].val_gain > 0
    assert (
        locked.sections[FIND].trade_off.runs["val"][FIND]
        == read_record(
            GateVerdict, given(loop_root / "rounds" / "2" / FIND / "gate.json")
        ).candidate_runs[FIND]
    )
    with refused(play, "lock", "the lock is already there"):
        play.steps.lock(loop=loop, operating_threshold="0.5")

    sealed = out / "sealed-runs.json"
    picks = [
        {"round": 1, "section": FIND, "runs": str(built["runs"]["better"]["sealed"])},
        {"round": 2, "section": FIND, "runs": str(built["runs"]["best"]["sealed"])},
    ]
    picks.extend(
        {
            "round": number,
            "section": FIND,
            "runs": str(built["runs"]["worse2"]["sealed"]),
        }
        for number in (3, 4, 5)
    )
    sealed.write_text(
        json.dumps(
            {"baseline": str(built["runs"]["baseline"]["sealed"]), "picks": picks[:-1]}
        ),
        encoding="utf-8",
    )
    with refused(play, "replay", "no sealed runs of the played pick"):
        play.steps.replay(loop=loop, sealed=sealed, questions=QUESTIONS_FILE)

    replay_refuses_another_prompts_file(play, loop, built, out, picks)

    sealed.write_text(
        json.dumps(
            {"baseline": str(built["runs"]["baseline"]["sealed"]), "picks": picks}
        ),
        encoding="utf-8",
    )
    play.steps.replay(loop=loop, sealed=sealed, questions=QUESTIONS_FILE)
    replay = read_record(Replay, given(loop_root / "replay.json"))
    assert replay.sections[FIND].verdict == "pass"
    assert replay.sections[FIND].positives == 20
    assert replay.sections[FIND].val_gain == pytest.approx(
        locked.sections[FIND].val_gain
    )
    column = {
        (point.round, point.section): point.sealed_ap_comb for point in replay.curve
    }
    assert column[(0, FIND)] is not None
    first, second, third = (column[(number, FIND)] for number in (1, 2, 3))
    assert first is not None and second is not None and third is not None
    assert second >= first > third
    assert replay.sections[FIND].operating[0].threshold == 0.5
    with refused(play, "replay", "the replay is already there"):
        play.steps.replay(loop=loop, sealed=sealed, questions=QUESTIONS_FILE)

    play.steps.curve(loop=loop, replay=loop_root / "replay.json")
    play.steps.curve(loop=loop)


def locked_edges(
    play: Play, loop: Path, built: dict, loop_root: Path, out: Path
) -> None:
    """The locked loop plays no round.

    Once the lock is written, every step that plays a round or writes a record a round rests on
    refuses, the self-test and the trade-off among them, and the locks are there already; a lock
    whose bytes changed is refused by its id; a copy of the loop record in another folder never
    reopens the loop; a logged gate summary that is not what its hashed gate record gives is
    refused on every read.
    """

    salt = out / "salt.txt"
    tags = out / "late-tags.json"
    tags.write_text(json.dumps({"clauses": {}}), encoding="utf-8")
    steps = play.steps
    playing = [
        ("rounds append", partial(steps.rounds_append, loop=loop)),
        (
            "select",
            partial(
                steps.select,
                loop=loop,
                incumbent=built["candidates"]["best"],
                candidate=[built["candidates"]["worse2"]],
            ),
        ),
        (
            "gate",
            partial(
                steps.gate,
                loop=loop,
                incumbent=built["candidates"]["best"],
                candidate=built["candidates"]["worse2"],
            ),
        ),
        (
            "validate",
            partial(
                steps.validate,
                loop=loop,
                baseline=built["sets"]["best"][0],
                candidate=built["sets"]["worse2"][0],
                tags=tags,
            ),
        ),
        (
            "brief",
            partial(
                steps.brief,
                loop=loop,
                incumbent=built["candidates"]["best"],
                salt_file=salt,
                questions=QUESTIONS_FILE,
            ),
        ),
        (
            "tradeoff",
            partial(steps.tradeoff, loop=loop, candidate=built["candidates"]["best"]),
        ),
        ("shadow", partial(steps.shadow, loop=loop, shadow=shadow_pairs(built))),
    ]
    for step, playable in playing:
        with refused(play, step, LOCKED):
            playable()
    with refused(play, "locks", "the locks record is already there"):
        steps.locks(**locks_kwargs(loop_root, built))
    (loop_root / "lock" / "tradeoff-find.json").unlink()
    with refused(play, "tradeoff", LOCKED):
        playing[-2][1]()
    with refused(play, "selftest", LOCKED):
        selftest(play, loop, built)

    lock_path = loop_root / "lock.json"
    original_lock = lock_path.read_text(encoding="utf-8")
    edited = json.loads(original_lock)
    edited["statement"] = "changed"
    lock_path.write_text(json.dumps(edited), encoding="utf-8")
    with refused(play, "rounds status", "the lock record's id is not its own sha256"):
        steps.rounds_status(loop=loop)
    lock_path.write_text(original_lock, encoding="utf-8")

    copy = out / "copy"
    copy.mkdir()
    (copy / "loop.json").write_bytes((loop_root / "loop.json").read_bytes())
    with refused(
        play,
        "rounds status",
        "loop.json: the loop names a root that is not its own folder",
    ):
        steps.rounds_status(loop=copy / "loop.json")

    log = loop_root / "rounds.jsonl"
    original = log.read_text(encoding="utf-8")
    lines = original.splitlines()
    first = json.loads(lines[0])
    first["sections"][FIND]["gate"]["seed"] += 1
    log.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
    with refused(
        play,
        "rounds status",
        "round 1 find: the logged gate summary is not what the gate record",
    ):
        steps.rounds_status(loop=loop)
    log.write_text(original, encoding="utf-8")
    steps.rounds_status(loop=loop)


def loop_end_to_end(play: Play, root: Path) -> None:
    """The whole loop in order under root.

    The locks are made once before Round 0, which freezes the loop under them, the locked seed
    and resamples, and the sealed set read for its sessions alone; a second Round 0 is refused,
    a selection before the self-test is refused, the self-test passes once and refuses an amount
    that is no probability, round 1 accepts better, which paid a KL penalty, round 2 plays
    against it and accepts best, three losses freeze the section, the lock names the winner, the
    replay passes it, and the locked loop plays no round.
    """

    built = world(root)
    loop_root = root / "loop"
    loop = loop_root / "loop.json"
    tune_side_locks(play, loop_root, built)
    play.steps.round0(**round0_kwargs(built, loop_root))
    frozen = read_loop(given(loop))
    round0 = read_record(Round0, given(loop_root / "round0.json"))
    assert frozen.locks.path == str(loop_root / "locks.json")
    assert frozen.reading_runs == {FIND: 1}
    assert frozen.resamples == RESAMPLES
    assert frozen.seed == SEED
    assert round0.views[FIND].spread == 0
    assert round0.views[FIND].runs == 2
    assert frozen.chars == CHARS
    assert frozen.splits["val"].count == 64
    assert set(frozen.sealed.model_dump()) == {
        "units",
        "units_sha256",
        "sessions",
        "sessions_sha256",
    }
    assert frozen.sealed.sessions == len(SESSIONS)
    assert "positives" not in frozen.sealed.model_dump()
    assert frozen.splits["val"].measured_leaves[FIND][:2] == [
        "too_long",
        "said_twice",
    ]
    assert [
        len(frozen.runs[split][FIND]) for split in ("random", "keyword", "val")
    ] == [
        2,
        2,
        2,
    ]
    first_run = baseline_reading("random")
    assert round0.tune[FIND].strata["random"].views[0].ap_overall == pytest.approx(
        average_precision(first_run.truth[OVERALL], first_run.probability[OVERALL])
    )
    with refused(play, "round0", "the loop is already there"):
        play.steps.round0(**round0_kwargs(built, loop_root))

    out = root / "out"
    out.mkdir()
    with refused(play, "select", "no find self-test; selftest writes it"):
        select(play, loop, built, "baseline", ["better"])
    with refused(play, "selftest", "--amount nan: not a probability"):
        selftest(play, loop, built, "nan")
    selftest(play, loop, built)
    assert read_record(SelfTest, given(loop_root / "selftest-find.json")).passes
    with refused(play, "selftest", "the self-test is already there"):
        selftest(play, loop, built)

    first_round_gate(
        play,
        loop,
        built,
        loop_root,
        first_round_select(play, loop, built, loop_root, out),
    )
    second_round(play, loop, built, loop_root, out)
    freeze(play, loop, built, loop_root, out)
    lock_and_replay(play, loop, built, loop_root, out)
    locked_edges(play, loop, built, loop_root, out)


def edges_refuse_what_does_not_belong(play: Play, root: Path) -> None:
    """Each refused by file.

    The baseline's Runs record listing no find run, one listing more runs than its Val list
    holds, Val runs asked under another file than the baseline, and the Round-0 runs in another
    order.
    """

    built, loop_root, loop = round_zero(play, root)
    baseline_runs = built["runs"]["baseline"]
    selftest(play, loop, built)

    content = json.loads(built["candidates"]["baseline"].read_text(encoding="utf-8"))
    own = Path(content["tune"]["random"])
    runs = json.loads(own.read_text(encoding="utf-8"))
    del runs["records"][FIND]
    trimmed = own.with_name("trimmed.json")
    trimmed.write_text(json.dumps(runs), encoding="utf-8")
    content["tune"]["random"] = str(trimmed)
    (root / "trimmed.json").write_text(json.dumps(content), encoding="utf-8")
    with refused(
        play,
        "select",
        "trimmed.json: tune.random: records: names other runs than the find call's",
    ):
        play.steps.select(
            loop=loop,
            incumbent=root / "trimmed.json",
            candidate=[built["candidates"]["worse"]],
        )

    runs = json.loads(own.read_text(encoding="utf-8"))
    runs["records"][FIND].append(runs["records"][FIND][0].replace("run-1", "run-3"))
    tripled = own.with_name("tripled.json")
    tripled.write_text(json.dumps(runs), encoding="utf-8")
    content["tune"]["random"] = str(tripled)
    (root / "tripled.json").write_text(json.dumps(content), encoding="utf-8")
    with refused(
        play,
        "select",
        "3 baseline find runs listed where the view reads 1 and its Val list holds 2",
    ):
        play.steps.select(
            loop=loop,
            incumbent=root / "tripled.json",
            candidate=[built["candidates"]["worse"]],
        )

    (loop_root / "selftest-find.json").unlink()
    with refused(play, "selftest", "the run was asked under another questions file"):
        play.steps.selftest(loop=loop, val=built["runs"]["better"]["val"])

    reordered = json.loads(baseline_runs["val"].read_text(encoding="utf-8"))
    reordered["records"][FIND].reverse()
    reordered_path = baseline_runs["val"].with_name("reordered.json")
    reordered_path.write_text(json.dumps(reordered), encoding="utf-8")
    with refused(
        play,
        "selftest",
        "not the loop's Round-0 baseline Val runs, file for file in run order",
    ):
        play.steps.selftest(loop=loop, val=reordered_path)


def round_zero_refuses_what_does_not_belong(play: Play, root: Path) -> None:
    """Under locks made: a Round 0 whose Val Runs record points at the sealed units file is refused by the files' bytes before a line of it is read.

    A root under a held-out path and a units file given as a template are refused by file; locks
    whose two Tune strata are declared on one units file are refused by the bytes too.
    """

    built = world(root)
    play.steps.locks(**locks_kwargs(root / "loop", built))
    sealed_units = built["units"]["sealed"]
    lines = sealed_units.read_text(encoding="utf-8").splitlines()
    first_unit = json.loads(lines[0])
    first_unit["leaves"] = ["nonsense"]
    sealed_units.write_text(
        "\n".join([json.dumps(first_unit), *lines[1:]]) + "\n", encoding="utf-8"
    )
    at_sealed = json.loads(built["runs"]["baseline"]["val"].read_text("utf-8"))
    at_sealed["units"] = str(sealed_units)
    at_sealed_path = built["runs"]["baseline"]["val"].with_name("at-sealed.json")
    at_sealed_path.write_text(json.dumps(at_sealed), encoding="utf-8")
    with refused(play, "round0", "two splits share a units file") as refusal:
        play.steps.round0(
            **{**round0_kwargs(built, root / "loop"), "val": at_sealed_path}
        )
    assert "nonsense" not in str(refusal.value)
    sealed_units.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with refused(
        play,
        "round0",
        "sits under a Val or Sealed folder, which never reaches a proposer",
    ):
        play.steps.round0(**round0_kwargs(built, root / "val" / "loop"))

    as_template = round0_kwargs(built, root / "loop")
    as_template["template"][-1] = f"merger={built['units']['random']}"
    with refused(play, "round0", "opens like JSON, which a template never does"):
        play.steps.round0(**as_template)

    one_file = locks_kwargs(root / "one-file", built)
    one_file["tune"][1] = f"keyword={built['runs']['baseline']['random']}"
    with refused(play, "locks", "two splits share a units file"):
        play.steps.locks(**one_file)

    other_val = under_other_prompts(
        built["runs"]["baseline"]["val"], "val-other-prompts"
    )
    with refused(
        play,
        "round0",
        "the baseline's Tune and Val runs were asked under different prompts files",
    ) as refusal:
        play.steps.round0(**{**round0_kwargs(built, root / "loop"), "val": other_val})
    assert "f" * 64 not in str(refusal.value)

    keyword_runs = built["runs"]["baseline"]["keyword"].parent
    rewritten = 0
    for path in sorted(keyword_runs.glob("run-*/*.json*")):
        text = path.read_text(encoding="utf-8")
        if PROMPTS_SHA in text:
            path.write_text(text.replace(PROMPTS_SHA, "f" * 64), encoding="utf-8")
            rewritten += 1
    assert rewritten >= 2
    with refused(
        play, "locks", "its two strata were asked under different prompts files"
    ) as refusal:
        play.steps.locks(**locks_kwargs(root / "two-prompts", built))
    assert "f" * 64 not in str(refusal.value)


def loop_with_the_shadow_left_to_later(play: Play, root: Path) -> None:
    """The shadow route refused at the locks.

    Locks with no pair and both refusals on record choose no shadow model; pairs and refusals
    together, and neither, are refused; Round 0 freezes a loop with no shadow; round 1's selection
    refuses a candidate naming shadow runs and picks one without; the shadow step then chooses
    carbon once from the loop's pinned Tune runs, is refused a second time and on a loop whose
    locks chose already.
    """

    built = world(root)
    loop_root = root / "loop"
    loop = loop_root / "loop.json"
    out = root / "out"
    out.mkdir()

    with refused(play, "locks", "shadow pairs and refusals given together"):
        play.steps.locks(
            **{**locks_kwargs(loop_root, built), "shadow_refused": refusals_of(built)}
        )
    with refused(play, "locks", "no shadow pair and no refusal given"):
        play.steps.locks(**{**locks_kwargs(loop_root, built), "shadow": []})
    play.steps.locks(**locks_kwargs(loop_root, built, shadows=False))
    locks = read_record(Locks, given(loop_root / "locks.json"))
    assert locks.shadow.chosen is None
    assert locks.shadow.models == []
    assert {refusal.name for refusal in locks.shadow.refused} == set(SHADOW_MODELS)
    assert all(
        refusal.file.sha256 == sha256_of(Path(refusal.file.path))
        for refusal in locks.shadow.refused
    )

    play.steps.round0(**round0_kwargs(built, loop_root))
    frozen = read_loop(given(loop))
    selftest(play, loop, built)
    brief(play, loop, built, out, "baseline")
    validate(
        play,
        loop,
        built,
        loop_root,
        1,
        ("baseline", "better"),
        ("find.questions.too_long",),
    )
    with refused(
        play,
        "select",
        "names shadow runs where the loop has no shadow model yet",
    ):
        select(play, loop, built, "baseline", ["better"])
    select(play, loop, built, "baseline", ["better-plain"])
    selection = read_record(
        Selection, given(loop_root / "rounds" / "1" / FIND / "selection.json")
    )
    assert selection.advances
    assert selection.candidates[0].shadow_runs is None

    play.steps.shadow(loop=loop, shadow=shadow_pairs(built))
    later = read_record(Shadow, given(loop_root / "shadow.json"))
    assert later.shadow.chosen == "carbon"
    assert later.loop == frozen.id
    assert [model.name for model in later.shadow.models] == ["haiku", "carbon"]
    with refused(play, "shadow", "shadow.json: a shadow model stands already"):
        play.steps.shadow(loop=loop, shadow=shadow_pairs(built))

    shadowed_root = root / "shadowed"
    play.steps.locks(**locks_kwargs(shadowed_root, built))
    play.steps.round0(**round0_kwargs(built, shadowed_root))
    with refused(play, "shadow", "shadow.json: a shadow model stands already"):
        play.steps.shadow(loop=shadowed_root / "loop.json", shadow=shadow_pairs(built))


def round_zero_reads_the_find_overall_as_the_run_declares_it(
    play: Play, root: Path
) -> None:
    """The baseline's Val AP_overall is the average precision of the object question's reply probability over the listed units, read through the run record's measured overall."""

    _, loop_root, _ = round_zero(play, root)
    round0 = read_record(Round0, given(loop_root / "round0.json"))
    reading = baseline_reading("val")

    assert round0.val[FIND].val.views[0].ap_overall == pytest.approx(
        average_precision(reading.truth[OVERALL], reading.probability[OVERALL])
    )

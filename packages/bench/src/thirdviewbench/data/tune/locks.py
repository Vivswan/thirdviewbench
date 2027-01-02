"""The Tune-only locks, made once before Round 0 from the baseline's Tune runs alone.

The shadow model: chosen among the models given by the find section's stratified Tune AP_comb,
the first named on a tie, or left to the shadow command with the route's refusals on record when
no pair could be run. A run pair is one model on both strata and lists the runs the baseline's
own pair lists. Nothing from Val or Sealed is read; the record states the rule and names the Tune
Runs records Round 0 takes, the baseline's own.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from thirdviewbench.contracts.refusal import Given, file_place
from thirdviewbench.contracts.sessions import ModelId
from thirdviewbench.contracts.tune.inputs import (
    CandidateFile,
    FileRecord,
    RunFile,
    Vocabulary,
)
from thirdviewbench.contracts.tune.locks import (
    Locks,
    ShadowLock,
    ShadowModel,
    ShadowRefusal,
)
from thirdviewbench.contracts.tune.loop import SplitRecord
from thirdviewbench.data.tune.constants import (
    FIND,
    SECTIONS,
    SHADOW_RULE,
    STRATA,
    VIEWS,
    VIEWS_OF,
    Section,
    Stratum,
    View,
)
from thirdviewbench.data.tune.formulas import mean_of
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.score import section_score
from thirdviewbench.data.tune.util import GivenPath, above, is_file_at, sha256_at


@dataclass(frozen=True)
class TuneRuns:
    """One run pair on Tune as the locks read it.

    Per stratum the reading of the find call, the mean over every run listed, the runs listed,
    the run files by hash, the Runs record by hash, the find section's characters and the one
    prompts file the runs were asked under, and the one model the pair's calls name on both
    strata.
    """

    readings: Mapping[Stratum, Mapping[View, Reading]]
    counts: Mapping[Stratum, Mapping[View, int]]
    files: Mapping[Stratum, Mapping[View, Sequence[RunFile]]]
    records: Mapping[Stratum, FileRecord]
    chars: Mapping[Section, int]
    prompts_sha256: str
    models: Sequence[ModelId]


def models_of(by_stratum: Mapping[Stratum, Sequence[str]], what: str) -> list[str]:
    """The one set of models a run pair's calls name: the same on both strata.

    Raises:
        ValueError: the two strata name different models.
    """

    if list(by_stratum["random"]) != list(by_stratum["keyword"]):
        raise ValueError(
            f"{what}: its calls name other models on Tune_random than on Tune_keyword; one "
            "pair is under one model"
        )

    return list(by_stratum["random"])


def require_like(own: TuneRuns, other: TuneRuns, what: str) -> None:
    """Refuse a run pair asked under another prompts file than the baseline's own, or listing other runs per stratum, so the comparison reads like for like.

    Raises:
        ValueError: the prompts file differs, or a count differs, named by stratum; never a hash.
    """

    if other.prompts_sha256 != own.prompts_sha256:
        raise ValueError(
            f"{what}: asked under another prompts file than the baseline's own pair"
        )

    for stratum in STRATA:
        for view in VIEWS:
            listed = other.counts[stratum].get(view, 0)
            expected = own.counts[stratum].get(view, 0)
            if listed != expected:
                raise ValueError(
                    f"{what}: lists {listed} {view} run(s) on Tune_{stratum} where the "
                    f"baseline's own pair lists {expected}"
                )


def stratified_ap_comb(
    section: Section, runs: TuneRuns, strata: Mapping[Stratum, SplitRecord]
) -> dict[Stratum, float | None]:
    """The find section's AP_comb per Tune stratum under the strata's frozen leaves and units, the runs' own characters, no length penalty."""

    figures: dict[Stratum, float | None] = {}
    for stratum in STRATA:
        score = section_score(
            section,
            {view: runs.readings[stratum][view] for view in VIEWS_OF[section]},
            runs.counts[stratum],
            strata[stratum].measured_leaves[section],
            strata[stratum].units_sha256,
            runs.chars[section],
            runs.chars[section],
        )
        figures[stratum] = score.ap_comb

    return figures


def files_of(runs: TuneRuns) -> dict[Stratum, dict[View, list[RunFile]]]:
    """The run files as the record lists them."""

    return {
        stratum: {view: list(files) for view, files in runs.files[stratum].items()}
        for stratum in STRATA
    }


def shadow_model(
    strata: Mapping[Stratum, SplitRecord], name: Given, runs: TuneRuns
) -> ShadowModel:
    """One shadow model's entry: the AP_comb per stratum under the find section, its stratified figure, and the score, the find section's stratified figure."""

    ap_comb = {
        section: stratified_ap_comb(section, runs, strata) for section in SECTIONS
    }
    stratified = {
        section: mean_of([ap_comb[section][stratum] for stratum in STRATA])
        for section in SECTIONS
    }

    return ShadowModel(
        name=name,
        requested_models=list(runs.models),
        runs=files_of(runs),
        ap_comb=ap_comb,
        stratified=stratified,
        score=stratified[FIND],
    )


def shadow_lock(
    strata: Mapping[Stratum, SplitRecord],
    own: TuneRuns,
    shadows: Sequence[tuple[Given, TuneRuns]],
) -> ShadowLock:
    """The shadow-model lock from the models given, in their order, each under another model than the primary's.

    Raises:
        ValueError: no model, a model named twice, a pair under the primary's own models, one listing other runs, or a model without a score.
    """

    if not shadows:
        raise ValueError("no shadow model given; the lock names one at least")

    names = [name for name, _ in shadows]
    if len(set(names)) != len(names):
        raise ValueError("--shadow: a shadow model is named twice")

    for number, (_, runs) in enumerate(shadows, 1):
        if list(runs.models) == list(own.models):
            raise ValueError(
                f"--shadow {number}: its calls name the baseline's own models, so it is no "
                "shadow"
            )

        require_like(own, runs, f"--shadow {number}")

    models = [shadow_model(strata, name, runs) for name, runs in shadows]
    scores: list[float] = []
    for model in models:
        if model.score is None:
            raise ValueError("a Tune stratum has no positive, so no shadow score")

        scores.append(model.score)

    best = 0
    for number in range(1, len(models)):
        if above(scores[number], scores[best]):
            best = number

    return ShadowLock(
        models=models, chosen=models[best].name, refused=[], rule=SHADOW_RULE
    )


def refused_shadow(refusals: Mapping[str, GivenPath]) -> ShadowLock:
    """The shadow lock when the route refused every shadow model: no model compared, no choice, each refusal file by name and hash, the choice left to the shadow command.

    Raises:
        ValueError: no refusal given, or a refusal file is not there, by the flag and the file as given.
    """

    if not refusals:
        raise ValueError(
            "no shadow pair and no refusal given; the lock names a pair per model or the "
            "route's refusal of it"
        )

    for given in refusals.values():
        if not is_file_at(given):
            raise ValueError(f"--shadow-refused {given.where}: no such file")

    return ShadowLock(
        models=[],
        chosen=None,
        refused=[
            ShadowRefusal(
                name=name,
                file=FileRecord(path=str(given.path), sha256=sha256_at(given)),
            )
            for name, given in refusals.items()
        ],
        rule=SHADOW_RULE,
    )


def locks_of(
    strata: Mapping[Stratum, SplitRecord],
    own: TuneRuns,
    shadows: Sequence[tuple[Given, TuneRuns]],
    refusals: Mapping[str, GivenPath],
    baseline: CandidateFile,
    vocabulary: Vocabulary,
    root: str,
    written_at: str,
) -> Locks:
    """The locks over the baseline's Tune runs under the root.

    The vocabulary the baseline set declares, the shadow lock from the models given or, with
    none, from the route's refusals, and the Tune Runs records Round 0 takes, the baseline's own.

    Raises:
        ValueError: pairs and refusals given together, or the lock cannot be read, as shadow_lock and refused_shadow refuse.
    """

    if shadows and refusals:
        raise ValueError(
            "shadow pairs and refusals given together; a model's pair was run or the route refused it"
        )

    return Locks(
        root=root,
        written_at=written_at,
        baseline=baseline,
        vocabulary=vocabulary,
        units={
            stratum: FileRecord(
                path=strata[stratum].units, sha256=strata[stratum].units_sha256
            )
            for stratum in STRATA
        },
        shadow=shadow_lock(strata, own, shadows)
        if shadows
        else refused_shadow(refusals),
        tune=dict(own.records),
    )


def chosen_words(lock: ShadowLock) -> str:
    """The chosen shadow model as a line names it: its number among the lock's models, or that none is chosen yet."""

    if lock.chosen is None:
        return "none yet; the shadow command chooses one"

    number = next(
        n for n, model in enumerate(lock.models, 1) if model.name == lock.chosen
    )

    return f"shadow {number}"


def text_of(locks: Locks) -> str:
    """The locks as text: each model with its figures, the choice and the Tune records Round 0 takes last."""

    lines = []
    for number, model in enumerate(locks.shadow.models, 1):
        sections = ", ".join(
            f"{section} {model.stratified[section]:.4f}" for section in SECTIONS
        )
        lines.append(
            f"shadow {number}: stratified AP_comb {sections}, score {model.score:.4f}"
        )
    lines.extend(
        f"shadow {number}: refused by the route, {file_place(refusal.file.path)}"
        for number, refusal in enumerate(locks.shadow.refused, 1)
    )
    lines.append(f"shadow model: {chosen_words(locks.shadow)} ({locks.shadow.rule})")
    lines.extend(
        f"Round 0 takes the Tune_{stratum} runs of {file_place(locks.tune[stratum].path)}"
        for stratum in STRATA
    )

    return "\n".join(lines) + "\n"

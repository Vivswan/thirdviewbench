"""The Tune-only lock on in-memory readings.

The shadow model by the find section's stratified Tune AP_comb with a tie to the first named, the
refusals of a same-model alternative, a pair under two models, a pair listing other runs, a
twice-named or missing model, and a record whose choice is not what its scores give.
"""

from collections.abc import Mapping
from pathlib import Path

import pytest
from helpers.tune import (
    SHA,
    candidate_file,
    placed,
    question_set,
    set_of,
    split_record,
    synthetic,
    truths_of,
)

from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.tune.inputs import FileRecord, RunFile
from thirdviewbench.contracts.tune.locks import Locks, Shadow
from thirdviewbench.data.tune.access import vocabulary_of
from thirdviewbench.data.tune.constants import FIND, STRATA, Section, Stratum
from thirdviewbench.data.tune.locks import (
    SHADOW_RULE,
    TuneRuns,
    locks_of,
    models_of,
    refused_shadow,
    shadow_lock,
)
from thirdviewbench.data.tune.locks import text_of as locks_text
from thirdviewbench.data.tune.reading import Reading, inverted, lifted
from thirdviewbench.data.tune.util import sha256_of

TRUTH = truths_of(48)
STRATA_RECORDS = {stratum: split_record(stratum, TRUTH) for stratum in STRATA}
BASELINE = candidate_file("baseline")
VOCABULARY = vocabulary_of(set_of(question_set()))
ROOT = "/loop-root"


def readings_of(seed: int) -> dict[Stratum, dict[Section, Reading]]:
    """The baseline's find readings per stratum off one seed."""

    return {stratum: {FIND: synthetic(seed, units=48)} for stratum in STRATA}


def tune_runs(
    readings: Mapping[Stratum, Mapping[Section, Reading]],
    models: tuple[str, ...] = ("example-model",),
    name: str = "own",
    counts: Mapping[Section, int] | None = None,
) -> TuneRuns:
    """A run pair as the locks read one, its files and records stubbed by hash under the name."""

    run = RunFile(
        records=FileRecord(path="r", sha256=SHA),
        counts=FileRecord(path="c", sha256=SHA),
    )
    listed = counts or {FIND: 1}

    return TuneRuns(
        readings=readings,
        counts={stratum: dict(listed) for stratum in STRATA},
        files={stratum: {FIND: [run]} for stratum in STRATA},
        records={
            stratum: FileRecord(path=f"{ROOT}/{name}-{stratum}.json", sha256=SHA)
            for stratum in STRATA
        },
        chars={FIND: 1000},
        prompts_sha256=SHA,
        models=models,
    )


def transformed(
    readings: Mapping[Stratum, Mapping[Section, Reading]], how: str
) -> dict[Stratum, dict[Section, Reading]]:
    """The readings lifted or inverted on both strata."""

    change = (lambda r: lifted(r, 0.3)) if how == "lifted" else inverted

    return {
        stratum: {view: change(reading) for view, reading in by_view.items()}
        for stratum, by_view in readings.items()
    }


def test_a_run_pair_is_one_model_on_both_strata() -> None:
    """Codex's swapped keyword runs: a pair whose strata name different models is no pair and is refused by the models named."""

    assert models_of({"random": ["a"], "keyword": ["a"]}, "--shadow x") == ["a"]
    with pytest.raises(
        ValueError,
        match=r"^--shadow x: its calls name other models on Tune_random than on Tune_keyword; one pair is under one model$",
    ):
        models_of({"random": ["a"], "keyword": ["b"]}, "--shadow x")


def test_the_shadow_model_with_the_higher_figure_is_chosen_and_a_tie_goes_to_the_first_named() -> (
    None
):
    """Two models' scores are the find section's stratified AP_comb; the higher wins, two equal ones go to the first named.

    No model, a model named twice, a pair under the primary's own models, and a pair listing
    other runs than the baseline's own are refused.
    """

    base = readings_of(1)
    own = tune_runs(base)
    haiku = tune_runs(transformed(base, "inverted"), models=("example-haiku",))
    carbon = tune_runs(transformed(base, "lifted"), models=("example-carbon",))

    lock = shadow_lock(
        STRATA_RECORDS, own, [(Given("haiku"), haiku), (Given("carbon"), carbon)]
    )
    assert lock.chosen == "carbon"
    assert lock.rule == SHADOW_RULE
    assert lock.models[0].requested_models == ["example-haiku"]
    assert lock.models[1].score == pytest.approx(lock.models[1].stratified[FIND])
    random_ap_comb = lock.models[1].ap_comb[FIND]["random"]
    keyword_ap_comb = lock.models[1].ap_comb[FIND]["keyword"]
    assert random_ap_comb is not None
    assert keyword_ap_comb is not None
    assert lock.models[1].stratified[FIND] == pytest.approx(
        (random_ap_comb + keyword_ap_comb) / 2
    )
    assert (
        shadow_lock(
            STRATA_RECORDS, own, [(Given("one"), carbon), (Given("two"), carbon)]
        ).chosen
        == "one"
    )
    assert shadow_lock(STRATA_RECORDS, own, [(Given("only"), haiku)]).chosen == "only"
    with pytest.raises(ValueError, match="no shadow model given"):
        shadow_lock(STRATA_RECORDS, own, [])
    with pytest.raises(ValueError, match="named twice"):
        shadow_lock(
            STRATA_RECORDS, own, [(Given("one"), carbon), (Given("one"), haiku)]
        )
    with pytest.raises(ValueError, match="its calls name the baseline's own models"):
        shadow_lock(STRATA_RECORDS, own, [(Given("own"), tune_runs(base))])
    with pytest.raises(
        ValueError,
        match=r"^--shadow 1: lists 2 find run\(s\) on Tune_random where the baseline's own pair lists 1$",
    ):
        shadow_lock(
            STRATA_RECORDS,
            own,
            [(Given("more"), tune_runs(base, ("example-haiku",), counts={FIND: 2}))],
        )


def test_the_locks_record_names_the_tune_runs_round_zero_takes_and_refuses_another_choice() -> (
    None
):
    """The record carries the baseline's Tune Runs records for Round 0 to take, the units by hash and the root.

    Read back with its chosen model flipped, it is refused; the text states the rule and the
    records.
    """

    base = readings_of(1)
    own = tune_runs(base)
    haiku = tune_runs(transformed(base, "inverted"), models=("h",))
    locks = locks_of(
        STRATA_RECORDS,
        own,
        [(Given("haiku"), haiku)],
        {},
        BASELINE,
        VOCABULARY,
        ROOT,
        "2026-01-01T00:00:00+00:00",
    )
    whole = locks.model_dump()

    assert locks.tune == own.records
    assert locks.units["random"].sha256 == SHA
    assert locks.root == ROOT
    assert locks.baseline == BASELINE
    assert locks.vocabulary == VOCABULARY
    assert locks.shadow.chosen == "haiku"
    assert Locks.model_validate(whole) == locks
    with pytest.raises(ValueError, match="is not the shadow model the scores give"):
        Locks.model_validate({**whole, "shadow": {**whole["shadow"], "chosen": "x"}})
    text = locks_text(locks)
    assert "shadow 1: stratified AP_comb " in text
    assert "shadow model: shadow 1 (" in text
    assert SHADOW_RULE in text
    assert "Round 0 takes the Tune_random runs of own-random.json" in text
    assert str(ROOT) not in text


def test_the_shadow_is_left_open_with_the_routes_refusals_on_record(
    tmp_path: Path,
) -> None:
    """With no pair run, the locks record every refused model by name and the runner's file by hash and choose none.

    Pairs and refusals together, neither, a missing refusal file, a refusal named twice, and a
    record claiming a choice with no model, or models beside refusals, are refused.
    """

    base = readings_of(1)
    own = tune_runs(base)
    refusals = {}
    for name in ("haiku", "carbon"):
        refusals[name] = tmp_path / f"{name}-refused.txt"
        refusals[name].write_text(
            f"{name}: the route fenced the JSON\n", encoding="utf-8"
        )

    locks = locks_of(
        STRATA_RECORDS,
        own,
        [],
        placed(refusals),
        BASELINE,
        VOCABULARY,
        ROOT,
        "2026-01-01T00:00:00+00:00",
    )
    assert locks.shadow.chosen is None
    assert locks.shadow.models == []
    assert [refusal.name for refusal in locks.shadow.refused] == ["haiku", "carbon"]
    assert locks.shadow.refused[0].file.sha256 == sha256_of(refusals["haiku"])
    assert "shadow model: none yet; the shadow command chooses one" in locks_text(locks)
    assert "shadow 1: refused by the route" in locks_text(locks)
    assert Locks.model_validate(locks.model_dump()) == locks

    haiku = tune_runs(transformed(base, "inverted"), models=("h",))
    with pytest.raises(ValueError, match="shadow pairs and refusals given together"):
        locks_of(
            STRATA_RECORDS,
            own,
            [(Given("haiku"), haiku)],
            placed(refusals),
            BASELINE,
            VOCABULARY,
            ROOT,
            "x",
        )
    with pytest.raises(ValueError, match="no shadow pair and no refusal given"):
        refused_shadow({})
    with pytest.raises(ValueError, match=r"^--shadow-refused none\.txt: no such file$"):
        refused_shadow(placed({"gone": tmp_path / "none.txt"}))

    whole = locks.model_dump()
    with pytest.raises(
        ValueError,
        match="names a chosen shadow model where every pair was refused",
    ):
        Locks.model_validate(
            {**whole, "shadow": {**whole["shadow"], "chosen": "haiku"}}
        )
    with pytest.raises(ValueError, match="either the models compared or the refusals"):
        Locks.model_validate({**whole, "shadow": {**whole["shadow"], "refused": []}})
    twice = [whole["shadow"]["refused"][0], whole["shadow"]["refused"][0]]
    with pytest.raises(ValueError, match="names a refused shadow model twice"):
        Locks.model_validate({**whole, "shadow": {**whole["shadow"], "refused": twice}})
    chosen = shadow_lock(STRATA_RECORDS, own, [(Given("haiku"), haiku)])
    with pytest.raises(ValueError, match="names no shadow model chosen"):
        Shadow(
            loop="ab" * 32,
            written_at="2026-01-01T00:00:00+00:00",
            baseline=BASELINE,
            shadow=locks.shadow,
        )
    assert (
        Shadow(
            loop="ab" * 32,
            written_at="2026-01-01T00:00:00+00:00",
            baseline=BASELINE,
            shadow=chosen,
        ).shadow.chosen
        == "haiku"
    )

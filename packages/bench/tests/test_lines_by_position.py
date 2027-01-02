"""Every line the audit and the tune loop print or persist about an input is rendered from a position and fixed words, pinned site by site with a planted value.

The plant is a stored absolute path under a hidden folder, a stored name, version or figure, or
the folder a run resolved an argument into. The line names the record by its basename, its line
or entry, or the round, and neither the line nor a persisted record carries the plant. A stored
word outside its pattern is refused at the contract by its field, never by its text.
"""

import copy
import errno
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal, get_args

import pytest
from helpers.audit import (
    DATA,
    LOGS,
    QUESTIONS,
    QUESTIONS_FILE,
    RETRY,
    WORKERS,
    FakeClock,
    exit_and_stderr,
    options,
    store_of,
    under_stand_ins,
)
from helpers.endpoint import AUDIT_ARGV
from helpers.tune import (
    LEAVES,
    LOOP_ID,
    SHA,
    candidate_file,
    given,
    loop_stub,
    placed,
    question_set,
    set_of,
    split_record,
    synthetic,
    truths_of,
    tune_entry_stub,
    val_score_stub,
    verdict_stub,
    write_audit,
    write_question_set,
    write_units,
)
from helpers.tune_loop import FUNCTIONS, brief, round_zero, validated
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

import thirdviewbench.data.audit.cli as audit_cli_module
from thirdviewbench.contracts.audit import AuditRecord, Call, Chosen, Counts
from thirdviewbench.contracts.calibration import Report
from thirdviewbench.contracts.classify import Classification
from thirdviewbench.contracts.questions import Measured
from thirdviewbench.contracts.refusal import Given, file_place
from thirdviewbench.contracts.sessions import (
    READER_RULE,
    Tail,
    Turn,
)
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.locks import Locks
from thirdviewbench.contracts.tune.score import LeafRow
from thirdviewbench.contracts.tune.words import TuneReason
from thirdviewbench.data.audit import run as run_module
from thirdviewbench.data.audit.call.classify import BACKEND as CLASSIFY_BACKEND
from thirdviewbench.data.audit.call.questions import question_source
from thirdviewbench.data.audit.call.tokens import reference_tokenizer
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import SetRun, run_beside, versions_of
from thirdviewbench.data.audit.run import Options, audit, existing
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.tune.access import (
    Loaded,
    read_audit,
    read_question_set,
    read_split,
    vocabulary_of,
)
from thirdviewbench.data.tune.constants import FIND, STRATA
from thirdviewbench.data.tune.frame import tune_entry
from thirdviewbench.data.tune.gate import selection_of, selection_words
from thirdviewbench.data.tune.locks import (
    TuneRuns,
    locks_of,
    models_of,
    refused_shadow,
    shadow_lock,
)
from thirdviewbench.data.tune.locks import text_of as locks_text
from thirdviewbench.data.tune.rounds import Pinned, require_pinned_readings
from thirdviewbench.data.tune.shapes import Split
from thirdviewbench.data.tune.util import parsed
from thirdviewbench.workers import GENERATED

# The plants: a folder no line may name, a word no line may carry, and a version no record was asked under.
HIDDEN = "/example/hidden/PLANTED"
PLANTED = "PLANTED"
OTHER_VERSION = "2099-01-01.9"

# The shapes a model identifier takes as routes and flags spell one: plain, dated, provider-qualified, revisioned and bracketed.
MODEL_SHAPES = (
    "gpt-4o",
    "example-model-2026-12-01",
    "vendor/example-model-2026-12-01",
    "example-model@rev1",
    "example-opus-4-6[1m]",
)

# The calibration's pinned run, and the hand-written question sets under the package.
CALIBRATION = DATA.parent / "calibration"
QUESTION_SETS = [QUESTIONS_FILE]

TRUTH = truths_of(48)
STRATA_RECORDS = {stratum: split_record(stratum, TRUTH) for stratum in STRATA}
VOCABULARY = vocabulary_of(set_of(question_set()))
WRITTEN_AT = "2026-01-01T00:00:00+00:00"


def carried(text: str, *more: str) -> list[str]:
    """The plants `text` carries: the hidden folder, the planted word, and every further value given."""

    return [plant for plant in (HIDDEN, PLANTED, *more) if plant in text]


def hidden(name: str) -> FileRecord:
    """A file pinned by hash under the hidden folder."""

    return FileRecord(path=f"{HIDDEN}/{name}", sha256=SHA)


def planted_file() -> CandidateFile:
    """A question set file whose stored name is the planted word and whose stored path is under the hidden folder."""

    return CandidateFile(
        name=PLANTED,
        path=f"{HIDDEN}/candidate.yaml",
        sha256=SHA,
    )


def loaded_at(name: str, chars: int) -> Loaded:
    """A Runs record as loaded from the hidden folder, no reading listed, the find characters given."""

    return Loaded(
        where=file_place(name),
        path=Path(f"{HIDDEN}/{name}"),
        split=Split(
            path=Path("units.jsonl"), sha256=SHA, sessions=(), uuids=(), truth={}
        ),
        readings={FIND: []},
        chars={FIND: chars},
        questions_sha256=SHA,
        prompts_sha256=SHA,
        models=("example-model",),
        files={FIND: []},
    )


def tune_runs(seed: int, models: tuple[str, ...], name: str) -> TuneRuns:
    """A run pair as the locks read one, its files under the hidden folder, its calls naming the models given."""

    run = RunFile(records=hidden("records.jsonl"), counts=hidden("counts.json"))

    return TuneRuns(
        readings={stratum: {FIND: synthetic(seed, units=48)} for stratum in STRATA},
        counts={stratum: {FIND: 1} for stratum in STRATA},
        files={stratum: {FIND: [run]} for stratum in STRATA},
        records={stratum: hidden(f"{name}-{stratum}.json") for stratum in STRATA},
        chars={FIND: 1000},
        prompts_sha256=SHA,
        models=models,
    )


def with_plant(document: dict, field: str, value: object) -> dict:
    """The document with the value planted at the dotted field, a figure stepping into a list."""

    planted = copy.deepcopy(document)
    *steps, last = field.split(".")
    at: object = planted
    for step in steps:
        at = at[int(step)] if isinstance(at, list) else at[step]
    if isinstance(at, list):
        at[int(last)] = value
    else:
        at[last] = value

    return planted


def first_record() -> dict:
    """The pinned records file's first record, as written."""

    first = DATA.joinpath("records.jsonl").read_text(encoding="utf-8").splitlines()[0]

    return json.loads(first)


def pinned_counts() -> dict:
    """The pinned counts.json, as written."""

    return json.loads(DATA.joinpath("counts.json").read_bytes())


def planted_out(tmp_path: Path, field: str, value: object) -> Path:
    """An --out folder holding the pinned records file, its first record's field planted, so a resume reads it."""

    out = tmp_path / "out"
    out.mkdir()
    lines = DATA.joinpath("records.jsonl").read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps(with_plant(first_record(), field, value))
    (out / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return out


def test_a_verdict_held_to_the_log_is_refused_by_its_file_and_a_fixed_reason(
    tmp_path: Path,
) -> None:
    """Each of the five holds, one fixed sentence after the verdict's basename: the record it pins a reading in, the log's own, the runs and the scores stay out of the line."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    winner = tune_entry_stub("better", score=0.9, loop=loop, folder=tmp_path)
    admitted_by = (hidden("selection.json"), hidden("validation.json"))
    sound = verdict_stub(winner.candidate, loop.baseline, True, admitted_by, loop)
    pinned = Pinned(
        val_runs=sound.incumbent_runs,
        incumbent_val=sound.reading.incumbent_val,
        incumbent_record=loop.round0,
        baseline_val=sound.reading.baseline_val,
        baseline_record=loop.round0,
    )
    path = tmp_path / "rounds" / "1" / FIND / "gate.json"
    held = {
        TuneReason.VAL_RUNS_NOT_PINNED: (
            sound.model_copy(update={"incumbent_runs": {}}),
            pinned,
        ),
        TuneReason.INCUMBENT_PINNED_ELSEWHERE: (
            sound.model_copy(update={"incumbent_pinned": hidden("gate.json")}),
            pinned,
        ),
        TuneReason.BASELINE_PINNED_ELSEWHERE: (
            sound.model_copy(update={"baseline_pinned": hidden("round0.json")}),
            pinned,
        ),
        TuneReason.INCUMBENT_READING_NOT_PINNED: (
            sound,
            pinned._replace(incumbent_val=val_score_stub(0.123456)),
        ),
        TuneReason.BASELINE_READING_NOT_ROUND0: (
            sound,
            pinned._replace(baseline_val=val_score_stub(0.654321)),
        ),
    }

    require_pinned_readings(sound, given(path).where, pinned)
    for reason, (verdict, pins) in held.items():
        with pytest.raises(ValueError) as refusal:
            require_pinned_readings(verdict, given(path).where, pins)
        assert str(refusal.value) == f"gate.json: {reason}"
        assert carried(str(refusal.value), str(tmp_path), "0.123456", "0.654321") == []


def test_a_candidate_whose_strata_differ_is_refused_by_its_files_basename() -> None:
    """The candidate's stored name and folder stay out of the line; its file's basename names it."""

    loads = {
        "random": loaded_at("tune_random.json", 1000),
        "keyword": loaded_at("tune_keyword.json", 1100),
    }

    with pytest.raises(ValueError) as refusal:
        tune_entry(FIND, loop_stub(TRUTH), planted_file(), loads, {}, None, None, None)

    assert str(refusal.value) == (
        "tune_random.json: asked under other find characters than the other Tune "
        "stratum's runs"
    )


def test_strata_under_different_prompts_files_are_refused_by_the_first_files_basename() -> (
    None
):
    """Two strata that share their characters but were asked under different prompts files make no Tune_score: the first stratum's file names the refusal, the hash never."""

    loads = {
        "random": loaded_at("tune_random.json", 1000),
        "keyword": replace(
            loaded_at("tune_keyword.json", 1000), prompts_sha256="f" * 64
        ),
    }

    with pytest.raises(ValueError) as refusal:
        tune_entry(FIND, loop_stub(TRUTH), planted_file(), loads, {}, None, None, None)

    assert str(refusal.value) == (
        "tune_random.json: asked under another prompts file than the other Tune "
        "stratum's runs"
    )
    assert "f" * 64 not in str(refusal.value)


def test_the_selection_says_its_pick_by_the_files_basename() -> None:
    """The line says the pick by its file's basename and the scores, for a candidate that advances and for one rejected alike; the candidate's stored name and folder reach neither line."""

    incumbent = tune_entry_stub("baseline", score=0.5)
    better = tune_entry_stub("better", score=0.9)
    planted = better.model_copy(update={"candidate": planted_file()})
    worse = planted.model_copy(update={"tune": incumbent.tune})

    advancing = selection_words(selection_of(LOOP_ID, 1, FIND, incumbent, [planted]))
    rejected = selection_words(selection_of(LOOP_ID, 1, FIND, incumbent, [worse]))

    assert advancing.startswith("candidate.yaml scores ")
    assert rejected.startswith("the best candidate candidate.yaml scores ")
    assert rejected.endswith("; the round is rejected with no Val call")
    assert carried(advancing) == carried(rejected) == []


def test_a_record_standing_twice_or_asked_elsewhere_is_refused_by_its_entry_in_the_set() -> (
    None
):
    """The set as given, its run and the entry: the record's session id, uuid and versions stay out of the line."""

    records = read_records(CALIBRATION / "records.jsonl")
    units = read_units(CALIBRATION / "units.jsonl")
    counts = run_beside(CALIBRATION / "records.jsonl")
    first = records[0]
    elsewhere = first.model_copy(update={"questions_sha256": "9" * 64})
    ids = (first.session_id, first.uuid, OTHER_VERSION)

    with pytest.raises(ValueError) as twice:
        versions_of(SetRun(Given("records"), 1, [first, first], units, counts), [0.5])
    with pytest.raises(ValueError) as asked:
        versions_of(SetRun(Given("records"), 1, [elsewhere], units, counts), [0.5])

    assert (
        str(twice.value)
        == "set records run 1: entry 2: a record of its turn stands twice"
    )
    assert str(asked.value) == (
        "set records run 1: entry 1: asked under another questions file or prompts file "
        "than the run record beside the records says"
    )
    assert carried(str(twice.value), *ids) == carried(str(asked.value), *ids) == []


def test_a_turn_recorded_twice_in_a_tune_run_is_refused_by_its_entry(
    tmp_path: Path,
) -> None:
    """The records file's basename and the entry, for a turn with a second standing record under another questions file and for a record asked under another version than counts.json says: no session id, uuid, hash or version in the line."""

    sha = write_question_set(tmp_path / "set.yaml")
    reading = synthetic(1, units=12)
    units = tmp_path / "units.jsonl"
    write_units(units, reading.truth, reading.sessions, reading.uuids)
    records = write_audit(
        tmp_path / "run-1", reading=reading, sha=sha, chars={FIND: 1200}, units=units
    )
    split = read_split(given(units), VOCABULARY)
    lines = records.read_text(encoding="utf-8").splitlines()
    ids = (reading.sessions[0], reading.uuids[0], OTHER_VERSION)

    under_another_file = with_plant(json.loads(lines[0]), "questions_sha256", "9" * 64)
    records.write_text(
        "\n".join([*lines, json.dumps(under_another_file)]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as twice:
        read_audit(given(records), split)
    first = with_plant(json.loads(lines[0]), "questions_sha256", "8" * 64)
    records.write_text(
        "\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as asked:
        read_audit(given(records), split)

    assert str(twice.value) == "records.jsonl: entry 13: stands twice"
    assert str(asked.value) == (
        "records.jsonl: entry 1: asked under another questions file or prompts file than "
        "counts.json says"
    )
    assert carried(str(twice.value), *ids) == carried(str(asked.value), *ids) == []


def test_the_loops_steps_name_their_files_by_basename_and_round_never_the_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The locks, Round 0, the bundle and the validation print their files by basename and the round; the loop's root, resolved from an argument, reaches no line, and the validation record holds no sentence."""

    built, loop_root, loop = round_zero(FUNCTIONS, tmp_path)
    brief(FUNCTIONS, loop, built, tmp_path, "baseline")
    passing = validated(FUNCTIONS, loop, built, loop_root)

    out = capsys.readouterr().out
    assert "Round 0 takes the Tune_random runs of " in out
    assert "round 1's bundle: " in out
    assert "candidate valid; written as " in out
    assert str(tmp_path) not in out
    checks = json.loads(passing.read_text(encoding="utf-8"))["checks"]
    assert checks and all("detail" not in check for check in checks)


def test_a_shadow_pair_is_refused_by_its_flag_and_the_locks_name_no_requested_model() -> (
    None
):
    """The flag and a fixed reason for a pair under two models, a model named twice and a pair under the baseline's own; the locks' text names each shadow by its number and the Tune records by basename, never a name, a requested model or a stored path."""

    own = tune_runs(1, ("example-model",), "own")
    other = tune_runs(2, (PLANTED,), "other")

    with pytest.raises(ValueError) as mixed:
        models_of({"random": [PLANTED], "keyword": ["example-model"]}, "--shadow 1")
    with pytest.raises(ValueError) as twice:
        shadow_lock(STRATA_RECORDS, own, [(PLANTED, other), (PLANTED, other)])
    with pytest.raises(ValueError) as same:
        shadow_lock(
            STRATA_RECORDS, own, [(PLANTED, tune_runs(2, ("example-model",), "same"))]
        )
    locks = locks_of(
        STRATA_RECORDS,
        own,
        [("haiku", other)],
        {},
        candidate_file("baseline"),
        VOCABULARY,
        HIDDEN,
        WRITTEN_AT,
    )
    text = locks_text(locks)

    assert str(mixed.value) == (
        "--shadow 1: its calls name other models on Tune_random than on Tune_keyword; one "
        "pair is under one model"
    )
    assert str(twice.value) == "--shadow: a shadow model is named twice"
    assert str(same.value) == (
        "--shadow 1: its calls name the baseline's own models, so it is no shadow"
    )
    assert "shadow 1: stratified AP_comb " in text
    assert "shadow model: shadow 1 (" in text
    assert "Round 0 takes the Tune_random runs of own-random.json" in text
    assert carried(text) == []


def locks_document() -> dict:
    """The locks record over the planted run pairs, as written."""

    own = tune_runs(1, ("example-model",), "own")
    other = tune_runs(2, ("example-haiku",), "other")
    locks = locks_of(
        STRATA_RECORDS,
        own,
        [("haiku", other)],
        {},
        candidate_file("baseline"),
        VOCABULARY,
        HIDDEN,
        WRITTEN_AT,
    )

    return locks.model_dump(mode="json")


@pytest.mark.parametrize(
    ("model", "document", "field"),
    [
        (CandidateFile, candidate_file("baseline").model_dump(), "name"),
        (Locks, locks_document(), "shadow.chosen"),
        (Locks, locks_document(), "shadow.models.0.name"),
        (Locks, locks_document(), "shadow.models.0.requested_models.0"),
        (AuditRecord, first_record(), "session_id"),
        (AuditRecord, first_record(), "uuid"),
        (AuditRecord, first_record(), "tokenizer"),
        (AuditRecord, first_record(), "reader_rule"),
        (AuditRecord, first_record(), "find.requested_model"),
        (Counts, pinned_counts(), "tokenizer"),
        (Counts, pinned_counts(), "run.reader_rule"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_a_stored_word_outside_its_pattern_is_refused_by_its_field_never_its_text(
    model: type[BaseModel], document: dict, field: str
) -> None:
    """A stored word, id or version holding a newline and a path is refused by the file's basename and the field's place on one line; the record as pinned reads."""

    parsed(model, json.dumps(document), file_place(Path("record.json")))

    with pytest.raises(ValueError) as refusal:
        parsed(
            model,
            json.dumps(with_plant(document, field, f"{PLANTED}\n{HIDDEN}")),
            file_place(Path("record.json")),
        )

    line = str(refusal.value)
    assert line.startswith(f"record.json: {field.rsplit('.', 1)[-1]}: ") or (
        line.startswith("record.json: ") and field.split(".")[-2] in line
    )
    assert "\n" not in line
    assert carried(line) == []


def test_a_chosen_class_with_no_probability_is_refused_by_its_place_never_its_name() -> (
    None
):
    """A choice question's answer choosing a class that passes the pattern but has no probability: refused by the field's place with fixed words, the class's name on no line, as the other validators of the contracts refuse."""

    document = {"choice": PLANTED, "probabilities": {"1": 1.0}}

    with pytest.raises(ValueError) as refusal:
        parsed(Chosen, json.dumps(document), file_place(Path("record.json")))

    line = str(refusal.value)
    assert line.startswith("record.json: ")
    assert line.endswith("chooses a class that has no probability")
    assert carried(line) == []


def test_every_pinned_record_and_question_set_reads_under_the_constrained_fields() -> (
    None
):
    """The pinned audits, units files, calibration report and question sets read through their contracts, so every word, id and version they hold is within its pattern."""

    for folder in (DATA, CALIBRATION):
        assert read_records(folder / "records.jsonl")
        assert run_beside(folder / "records.jsonl").tokenizer
        assert read_units(folder / "units.jsonl").units
    assert read_units(DATA / "synthetic" / "units.jsonl").units
    assert Report.model_validate_json(CALIBRATION.joinpath("report.json").read_bytes())
    assert QUESTION_SETS
    for path in QUESTION_SETS:
        assert question_source(path).sha256 == read_question_set(given(path)).sha256


@pytest.mark.parametrize("model", MODEL_SHAPES, ids=MODEL_SHAPES)
def test_a_stored_model_identifier_of_any_shape_reads_in_a_record_a_classification_and_a_tail(
    model: str,
) -> None:
    """A model identifier as a route or a flag spells one, plain, dated, provider-qualified, revisioned or bracketed, reads under the audit's, the worker's and the sessions reader's contracts alike.

    One holding whitespace is refused by its field, never by its text.
    """

    record = with_plant(
        with_plant(first_record(), "find.model", model), "find.requested_model", model
    )
    classification = json.loads(
        DATA.parent.joinpath("classify", "expected.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    classification = with_plant(
        with_plant(classification, "model", model), "requested_model", model
    )
    tail = {
        "kind": "tail",
        "session_id": record["session_id"],
        "path": "<log>",
        "span": [],
        "model": model,
        "reader_rule": READER_RULE,
        "log_format": "claude-code",
        "relay_patterns": {"source": "none"},
    }

    assert (
        parsed(
            AuditRecord, json.dumps(record), file_place(Path("record.json"))
        ).find.model
        == model
    )
    assert (
        parsed(
            Classification, json.dumps(classification), file_place(Path("record.json"))
        ).model
        == model
    )
    assert parsed(Tail, json.dumps(tail), file_place(Path("tail.json"))).model == model
    with pytest.raises(ValueError) as refusal:
        parsed(
            Tail,
            json.dumps({**tail, "model": f"{model} {PLANTED}"}),
            file_place(Path("tail.json")),
        )
    assert str(refusal.value).startswith("tail.json: model: ")
    assert carried(str(refusal.value), model) == []


def test_a_stored_class_outside_the_sets_offer_is_refused_by_the_answers_place_before_any_count(
    tmp_path: Path,
) -> None:
    """A record whose find call chose a class its question never offers, a valid class name the set lacks, is refused at the records' read, by its line and the answer's place, before any count reads it.

    On a resume the set's own offer holds it; on a report the run record's counted offer does.
    """

    first = first_record()
    overall = run_beside(DATA / "records.jsonl").run.measured["find"].overall.question
    question = next(
        name
        for name, answer in first["find"]["answers"].items()
        if isinstance(answer, dict) and "choice" in answer and name != overall
    )
    place = list(first["find"]["answers"]).index(question) + 1
    out = planted_out(tmp_path, f"find.answers.{question}.choice", PLANTED)
    lines = out.joinpath("records.jsonl").read_text(encoding="utf-8").splitlines()
    planted = with_plant(
        json.loads(lines[0]), f"find.answers.{question}.probabilities", {PLANTED: 1.0}
    )
    out.joinpath("records.jsonl").write_text(
        "\n".join([json.dumps(planted), *lines[1:]]) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError) as resumed:
        existing(options(out))
    record = read_records(out / "records.jsonl")[0]
    units = read_units(DATA / "units.jsonl")
    counts = (
        run_beside(out / "records.jsonl")
        if (out / "counts.json").exists()
        else run_beside(DATA / "records.jsonl")
    )
    with pytest.raises(ValueError) as reported:
        versions_of(SetRun(Given("records"), 1, [record], units, counts), [0.5])

    reason = f"answer {place}: names a class its question never offers"
    assert str(resumed.value) == f"records.jsonl:1: {reason}"
    assert str(reported.value) == f"set records run 1: entry 1: {reason}"
    assert carried(str(resumed.value)) == carried(str(reported.value)) == []


@pytest.mark.parametrize(
    ("field", "opening"),
    [
        ("choices.object", "audit report: counts.json: choices"),
        ("run.measured.find.leaves.0", "audit report: counts.json: run"),
    ],
    ids=["a class key", "a measured leaf"],
)
def test_a_stored_name_outside_its_shape_in_the_run_record_is_refused_by_position_at_the_report(
    field: str, opening: str, tmp_path: Path
) -> None:
    """A class key or a measured leaf holding a newline and a path in counts.json is refused when the report reads the run record, one line by the file, the place and the kind, never the text; no report is built from it."""

    for name in ("records.jsonl", "units.jsonl"):
        shutil.copyfile(DATA / name, tmp_path / name)
    counts = pinned_counts()
    if field == "choices.object":
        counts["choices"]["object"] = {
            f"{PLANTED}\n{HIDDEN}": 1,
            **counts["choices"]["object"],
        }
    else:
        counts = with_plant(counts, field, f"{PLANTED}\n{HIDDEN}")
    tmp_path.joinpath("counts.json").write_text(json.dumps(counts), encoding="utf-8")

    code, err = exit_and_stderr(
        [
            "audit",
            "report",
            "--questions",
            str(QUESTIONS_FILE),
            str(tmp_path / "records.jsonl"),
            "--units",
            str(tmp_path / "units.jsonl"),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    assert err == ""
    assert isinstance(code, str) and code.startswith(opening)
    assert "\n" not in code
    assert carried(code, str(tmp_path)) == []
    assert not (tmp_path / "report.json").exists()


def test_the_audit_run_says_a_file_under_out_the_system_refuses_by_the_flag_the_files_name_and_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder standing where counts.json goes ends the run on one line: the command, the flag, the file's fixed name and the errno's kind, never the resolved path, whose basename the line once carried."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "counts.json").mkdir()
    under_stand_ins(monkeypatch)

    code, err = exit_and_stderr(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--store",
            str(store_of(out)),
        ]
    )

    assert code == "audit run: --out: counts.json: Is a directory"
    assert str(tmp_path) not in err


def test_the_audit_report_says_a_destination_the_system_refuses_by_the_flag_and_the_errnos_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A destination the system denies ends the report on one line: the command, the flag and the errno's kind, never the error's own path or words.

    The line once carried the path's basename and the strerror. The denial is injected with
    planted words, since the checks run as a user the system denies nothing.
    """

    for name in ("records.jsonl", "units.jsonl", "counts.json"):
        shutil.copyfile(CALIBRATION / name, tmp_path / name)
    out = tmp_path / "report.json"
    written = Path.write_text

    def denied(self: Path, *args: object, **kwargs: object) -> int:
        if self.name == out.name:
            raise PermissionError(errno.EACCES, "planted words", "planted path")
        return written(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", denied)

    code, err = exit_and_stderr(
        [
            "audit",
            "report",
            "--questions",
            str(QUESTIONS_FILE),
            str(tmp_path / "records.jsonl"),
            "--units",
            str(tmp_path / "units.jsonl"),
            "--out",
            str(out),
        ]
    )

    assert (code, err) == ("audit report: --out: Permission denied", "")


def test_the_default_audit_writes_its_records_and_counts_under_the_closed_sets_tokenizer_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run with no --tokenizer counts with the reference tokenizer and names it by the closed set's member, so every record and the run record read back; an audit of 91cb91e named it after the library and read back nothing."""

    out = tmp_path / "out"

    def with_the_default_tokenizer(run_options: Options) -> Counts:
        return audit(
            replace(
                run_options, workers=WORKERS, retry=RETRY, clock=FakeClock().clock()
            )
        )

    monkeypatch.setattr(audit_cli_module, "audit", with_the_default_tokenizer)

    code, _ = exit_and_stderr(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--store",
            str(store_of(out)),
        ]
    )

    assert code == 0
    assert reference_tokenizer().name == "o200k_base"
    records = read_records(out / "records.jsonl")
    assert len(records) == 6
    assert {record.tokenizer for record in records} == {"o200k_base"}
    assert run_beside(out / "records.jsonl").tokenizer == "o200k_base"


def test_a_shadow_named_by_a_model_identifier_of_any_shape_keeps_its_lock(
    tmp_path: Path,
) -> None:
    """A lock whose shadows carry the model identifier itself as their names, provider-qualified, revisioned or bracketed, reads whole: the models, the chosen one and a refusal by name."""

    own = tune_runs(1, ("example-model",), "own")
    names = (
        "vendor/example-model@rev",
        "example-opus-4-6[1m]",
        "example-model-2026-12-01",
    )
    shadows = [
        (Given(name), tune_runs(2 + n, (f"other-{n}",), f"shadow-{n}"))
        for n, name in enumerate(names)
    ]

    locks = locks_of(
        STRATA_RECORDS,
        own,
        shadows,
        {},
        candidate_file("baseline"),
        VOCABULARY,
        HIDDEN,
        WRITTEN_AT,
    )
    files = {Given(name): tmp_path / f"{n}.json" for n, name in enumerate(names)}
    for path in files.values():
        path.write_text("{}", encoding="utf-8")
    refused = refused_shadow(placed(files))

    read = parsed(Locks, locks.model_dump_json(), file_place(Path("locks.json")))
    assert [model.name for model in read.shadow.models] == list(names)
    assert read.shadow.chosen in names
    assert [refusal.name for refusal in refused.refused] == list(names)
    assert carried(locks_text(read)) == []


def test_a_weighed_class_outside_the_offer_and_an_uncounted_measured_leaf_are_refused_at_read(
    tmp_path: Path,
) -> None:
    """A record whose probabilities weigh a class its question never offers, the chosen one offered, is refused at the records' read by the answer's place.

    A run record measuring a leaf the counts never counted is refused at its read by the leaf's
    place; neither reaches a row.
    """

    first = first_record()
    overall = run_beside(DATA / "records.jsonl").run.measured["find"].overall.question
    question = next(
        name
        for name, answer in first["find"]["answers"].items()
        if isinstance(answer, dict) and "choice" in answer and name != overall
    )
    weighed = {**first["find"]["answers"][question]["probabilities"], "unoffered": 0.0}
    out = planted_out(tmp_path, f"find.answers.{question}.probabilities", weighed)
    place = list(first["find"]["answers"]).index(question) + 1
    counts = pinned_counts()
    counts["run"]["measured"]["find"]["leaves"].append("unoffered")
    (tmp_path / "counts.json").write_text(json.dumps(counts), encoding="utf-8")
    shutil.copyfile(DATA / "records.jsonl", tmp_path / "records.jsonl")

    with pytest.raises(ValueError) as weighing:
        existing(options(out))
    with pytest.raises(ValueError) as measuring:
        run_beside(tmp_path / "records.jsonl")

    assert (
        str(weighing.value)
        == f"records.jsonl:1: answer {place}: names a class its question never offers"
    )
    assert str(measuring.value).startswith("counts.json: run")
    assert str(measuring.value).endswith("names a measured leaf the run never counted")
    assert carried(str(measuring.value), "unoffered") == []


def test_a_log_under_a_symlinked_folder_is_named_as_the_operator_gave_it_never_by_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path argument that is a symlink into a folder the operator never named: the records, the run record and the stdout name the log by the argument and the file beneath it, the target folder nowhere."""

    hidden = tmp_path / "PLANTED"
    hidden.mkdir()
    shutil.copyfile(LOGS / "one.jsonl", hidden / "one.jsonl")
    (tmp_path / "logs").symlink_to(hidden)
    monkeypatch.chdir(tmp_path)
    under_stand_ins(monkeypatch)

    code, err = exit_and_stderr(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            "logs",
            *AUDIT_ARGV,
            "--out",
            "out",
            "--store",
            "store",
        ]
    )
    printed = capsys.readouterr().out

    assert code == 0
    written = "".join(
        path.read_text(encoding="utf-8") for path in (tmp_path / "out").glob("*.json*")
    )
    assert "PLANTED" not in printed + err + written
    assert {
        record.path for record in read_records(tmp_path / "out" / "records.jsonl")
    } == {"logs/one.jsonl"}


@pytest.mark.parametrize("kind", ["a permission error", "a validation report"])
def test_a_sessions_failure_is_said_by_its_kind_and_place_never_by_the_exceptions_text_or_path(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session that ends in an OS error naming a path under a planted folder, or in pydantic's report over a planted value, is said on stderr by the session and the errno's kind, or the field and the kind.

    The command's boundary says it once more; the planted folder, the error's own words and the
    planted value reach no line. The line once carried the path's basename and the strerror.
    """

    out = tmp_path / "out"
    under_stand_ins(monkeypatch)
    planted = f"{PLANTED}\n{HIDDEN}"

    def failing(*_: object, **__: object) -> object:
        if kind == "a permission error":
            raise PermissionError(
                errno.EACCES, "planted words", f"{tmp_path}/{PLANTED}/log.jsonl"
            )
        try:
            AuditRecord.model_validate({**first_record(), "tokenizer": planted})
        except ValueError as error:
            raise error from None
        raise AssertionError("the planted record passed")

    monkeypatch.setattr(run_module, "audit_session", failing)

    code, err = exit_and_stderr(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--store",
            str(store_of(out)),
        ]
    )

    assert isinstance(code, str) and code.startswith("audit run: ")
    assert re.search(
        r"session [0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12} failed: ",
        err,
    )
    assert carried(err + code, str(tmp_path), "input_value", "planted words") == []
    if kind == "a permission error":
        assert "failed: Permission denied, finishing" in err
    else:
        assert "failed: tokenizer: Input should be " in err


# The reader rule the generated sessions schema declares, which the sessions worker reads before any request and writes into every turn.
READER_RULE_CONST = re.compile(r'"reader_rule":\s*\{\s*"const":\s*"([^"]+)"')


def received_as(model: type[BaseModel], field: str) -> object:
    """The shape a record's field holds a value to, its constraints with its type."""

    info = model.model_fields[field]
    if info.metadata:
        return Annotated[(info.annotation, *info.metadata)]

    return info.annotation


def shipped_defaults() -> list[tuple[str, object, object]]:
    """Every value the shipped code writes without a flag, read off the code that writes it and never a hand list, each with the shape of the field that receives it.

    The reference tokenizer, the reader rule the sessions worker reads off the generated schema
    and the audit holds its records to, the backend the classify call declares, the production
    set's version, names and classes, and the canonical leaves the run measures.
    """

    backends = [CLASSIFY_BACKEND]
    schema = (GENERATED / "sessions.schema.ts").read_text(encoding="utf-8")
    rules = READER_RULE_CONST.findall(schema)
    assert rules, "the sessions worker's default is read off its own schema"
    source = QUESTIONS
    find = source.texts.find
    leaves = LEAVES
    leaf_item = get_args(received_as(Measured, "leaves"))[0]
    name_key = get_args(received_as(Call, "answers"))[0]
    class_key = get_args(received_as(Chosen, "probabilities"))[0]

    return [
        (
            "the reference tokenizer",
            reference_tokenizer().name,
            received_as(AuditRecord, "tokenizer"),
        ),
        (
            "the reader rule the audit runs under",
            READER_RULE,
            received_as(Turn, "reader_rule"),
        ),
        (
            "the reader rule a record keeps",
            READER_RULE,
            received_as(AuditRecord, "reader_rule"),
        ),
        *(
            (
                "the reader rule the sessions worker writes",
                rule,
                received_as(Turn, "reader_rule"),
            )
            for rule in rules
        ),
        *(
            (
                "the backend the classify call declares",
                backend,
                received_as(Classification, "backend"),
            )
            for backend in backends
        ),
        *(
            ("the backend a record keeps", backend, received_as(Call, "backend"))
            for backend in backends
        ),
        *(("a leaf of the vocabulary measured", leaf, leaf_item) for leaf in leaves),
        *(
            ("a leaf of the vocabulary in a row", leaf, received_as(LeafRow, "leaf"))
            for leaf in leaves
        ),
        *(
            ("a production question's name", name, name_key)
            for name in (*find.questions, *find.choices)
        ),
        *(
            ("a production class", cls, class_key)
            for classes in find.choices.values()
            for cls in classes
        ),
    ]


def passes(value: object, shape: object) -> bool:
    """Whether a value passes a field's shape."""

    try:
        TypeAdapter(shape).validate_python(value)
    except ValidationError:
        return False

    return True


def test_every_shipped_default_passes_its_closed_set() -> None:
    """Every name a run writes without a flag passes the closed set of the field that receives it, each read off the code that writes it: a default outside its set would lose the default path's records, as an earlier spelling of the tokenizer did."""

    checks = shipped_defaults()

    assert [what for what, value, shape in checks if not passes(value, shape)] == []
    assert len(checks) >= 20


def test_the_defaults_check_turns_red_when_a_receiving_set_drops_the_declared_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Call.backend narrowed to a foreign member the classify call never declares, as a copy of the contract missing the declared member would read: the backend's check against the record fails, and that one alone.

    The declared backend is planted here as a member both receiving sets hold, so the control
    measures the receiving set's change alone, whatever the production default reads; the
    receiving set drops the declared member by naming a foreign one, never by an empty Literal,
    which a one-member set would otherwise leave.
    """

    accepted = set(get_args(received_as(Call, "backend"))) & set(
        get_args(received_as(Classification, "backend"))
    )
    planted = min(accepted)
    monkeypatch.setitem(globals(), "CLASSIFY_BACKEND", planted)
    monkeypatch.setitem(
        Call.__pydantic_fields__,
        "backend",
        FieldInfo.from_annotation(Literal["planted-backend"]),
    )

    failing = [
        what for what, value, shape in shipped_defaults() if not passes(value, shape)
    ]

    assert failing == ["the backend a record keeps"]


def test_the_progress_line_counts_a_sessions_positives_under_a_relative_log_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A log named by a relative path: the session's progress line counts the positives its records carry, the tally keyed by the path as given on the record's side and the session's alike; keyed by one side's resolved path, it said 0 positive."""

    (tmp_path / "logs").mkdir()
    shutil.copyfile(LOGS / "one.jsonl", tmp_path / "logs" / "one.jsonl")
    monkeypatch.chdir(tmp_path)
    under_stand_ins(monkeypatch)

    code, err = exit_and_stderr(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            "logs",
            *AUDIT_ARGV,
            "--out",
            "out",
            "--store",
            "store",
        ]
    )
    records = read_records(tmp_path / "out" / "records.jsonl")
    positives = sum(record.positive for record in records)

    assert code == 0
    assert positives > 0
    assert re.search(
        rf"session [0-9a-f]{{8}}: [0-9]+ turns, {positives} positive, 0 failed", err
    )

"""The question set's structure as the file carries it, through the audit and the report with the stand-in workers.

A candidate that reshapes the production set: its overall a yes-or-no question of its own, the
object question a helper with a class more, a leaf added. The run asks every question of the
first request on every turn, records
every measured leaf as a raw probability, reads the overall from the declared question alone,
gates the block request on that probability under --block-gate, holds the gate on resume, writes
the run record with what the set measures on every run, and the dry run holds the units file to
the set. The report rates the declared overall and leaves and never a helper.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import (
    DATA,
    EXPECTED_COUNTS,
    EXPECTED_LINES,
    LOGS,
    ONE,
    QUESTIONS,
    QUESTIONS_FILE,
    SESSION_ONE,
    StillClock,
    options,
    question_document,
    question_file,
    records_of,
)
from helpers.endpoint import AUDIT_ARGV

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import AuditRecord, Chosen, Counts, Run, RunReason
from thirdviewbench.contracts.calibration import ChoiceReport, QuestionReport, Report
from thirdviewbench.contracts.questions import Measured, Overall
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.call.questions import (
    QuestionSource,
    question_source,
)
from thirdviewbench.data.audit.records.records import Evidence, counts_of, read_records
from thirdviewbench.data.audit.report import SetRun, report_of, run_beside
from thirdviewbench.data.audit.run import DEFAULT_BLOCK_GATE, audit, existing, plan
from thirdviewbench.data.audit.walk.units import UnitsFile, read_units
from thirdviewbench.readers.refused import FileRefusalError

# The production set, which the candidate is derived from.
PRODUCTION = QUESTIONS

# The session the candidate's log is.
SESSION = "66666666-6666-4666-8666-666666666666"

# The production set's nine leaves of the reader's pushback.
NINE = [leaf for leaf in PRODUCTION.texts.find.leaves if leaf != "restated_rule"]

# The texts the candidate adds: its overall for the find call, and one leaf.
OBJECTION = "Does the reader turn push back on how the AI's chat reply was shown?"
TERSE_FIND = "Does the reader say the block is too terse: a bare answer where the reader wanted the steps or the reasoning?"

# The units file over the hand-written logs, and that file's units as a list.
UNITS = DATA / "units.jsonl"
UNIT_LINES = UNITS.read_text(encoding="utf-8").splitlines()

# The first log's pushback turn, which the units file lists as negative under another uuid and the refusals below relabel.
PUSHBACK = {"session": SESSION_ONE, "uuid": "0a0a0003-0000-4000-8000-000000000000"}

# A sentence of a unit's own that no refusal may print, as a leaf, a choice key or a class.
PLANTED = "could this reader take the answer from the first screen"


def restructured() -> dict[str, object]:
    """The production set reshaped as a candidate: the find call's overall a new yes-or-no question, the object question a helper offering one class more, a leaf added, the restated rule left as a helper."""

    doc = question_document(PRODUCTION.path)
    find: dict[str, object] = doc["find"]
    find_questions: dict[str, str] = find["questions"]
    find_choices: dict[str, dict[str, str]] = find["choices"]
    find_questions["objection"] = OBJECTION
    find_questions["too_terse"] = TERSE_FIND
    find_choices["object"]["unsure"] = "The reader's objection cannot be placed."
    find["overall"] = {"question": "objection"}
    find["leaves"] = [*NINE, "too_terse"]

    return doc


def written(tmp_path: Path) -> Path:
    """The candidate written under tmp_path."""

    return question_file(tmp_path / "shape.yaml", restructured())


def log_of(tmp_path: Path) -> Path:
    """A log of one session under tmp_path: a terse reply the reader objects to with the new leaf and an unplaced object, a fuller reply thanked with the object read as the reply and no objection, and a close read as none."""

    turns = [
        ("user", "Show me the tree."),
        ("assistant", "Here is the tree. [too_terse]"),
        ("user", "Too terse. [objection][object=unsure]"),
        ("assistant", "A fuller tree."),
        ("user", "Thanks. [object=reply]"),
        ("assistant", "Welcome."),
        ("user", "Ok. [object=none]"),
    ]
    records = []
    for index, (role, text) in enumerate(turns, 1):
        record: dict[str, object] = {
            "type": role,
            "sessionId": SESSION,
            "uuid": f"0f0f{index:04x}-0000-4000-8000-000000000000",
            "timestamp": f"2026-01-07T09:{index:02d}:00.000Z",
            "isSidechain": False,
        }
        if role == "user":
            record["message"] = {"role": "user", "content": text}
        else:
            record["message"] = {
                "id": f"msg_f{index}",
                "role": "assistant",
                "model": "example-model",
                "content": [{"type": "text", "text": text}],
            }
        records.append(record)

    log = tmp_path / "logs" / "shape.jsonl"
    log.parent.mkdir()
    log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    return log


def uuid_of(index: int) -> str:
    """The uuid of the log's record `index`."""

    return f"0f0f{index:04x}-0000-4000-8000-000000000000"


def sent_requests(
    folder: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """The classify requests the stand-in read under `folder`, in two: the find call's first requests and its block requests, every request one of them."""

    requests: list[dict[str, object]] = [
        json.loads(line)
        for line in (folder / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all("ai_before" in r["state"] for r in requests)

    return (
        [r for r in requests if r["questions"][0]["name"] == "q1"],
        [r for r in requests if r["questions"][0]["name"] == "b0"],
    )


def question_names(request: dict[str, object]) -> tuple[str, ...]:
    """The wire names of a request's questions, in order."""

    questions: list[dict[str, str]] = request["questions"]

    return tuple(question["name"] for question in questions)


def rows_of(
    report: Report,
) -> tuple[list[str], dict[str, QuestionReport | ChoiceReport]]:
    """The row names of the report's one block, and its rows by name."""

    (block,) = report.versions

    return [q.name for q in block.questions], {q.name: q for q in block.questions}


def wired(tmp_path: Path, source: QuestionSource) -> Path:
    """The set's wire names as the stand-in reads them from STAND_IN_NAMES: a JSON table by wire name under tmp_path."""

    path = tmp_path / "names.json"
    path.write_text(json.dumps(dict(source.names)), encoding="utf-8")

    return path


def units_of(tmp_path: Path, lines: list[dict[str, object]]) -> Path:
    """A units file of `lines` under tmp_path."""

    path = tmp_path / "units.jsonl"
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )

    return path


def test_a_reshaped_set_is_asked_recorded_counted_and_reported_by_its_own_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate reshaped from the production set is asked, recorded, counted and reported by its own structure, never the module's.

    Its overall is a yes-or-no question of its own, its object question a helper with a class
    more, and a leaf is added: the first request asks its fourteen questions on every turn, every
    record holds a raw probability per measured leaf, positive follows the declared question and
    not the object's reply class, the block request goes on the declared probability alone, the
    counts and the report follow the file.

    The thanked turn reads the object as the reply at 0.9 and the objection at 0.1: not
    positive and no block request, where the overall read from the object would make it both.
    The objecting turn is positive with its block request, its new leaf at 0.9, its object
    unsure, a class the set added. The report rates the pushback row, the ten leaves and the
    choice questions, and never the restated rule, the helper, though every record answers it.

    Under the cliff the thanked and the closing turns would hold no leaf at all.
    """

    source = question_source(written(tmp_path))
    log = log_of(tmp_path)
    units = read_units(
        units_of(
            tmp_path,
            [
                {
                    "session": SESSION,
                    "uuid": uuid_of(3),
                    "label": "positive",
                    "leaves": ["too_terse"],
                    "choices": {"object": "unsure"},
                },
                {
                    "session": SESSION,
                    "uuid": uuid_of(5),
                    "label": "negative",
                    "leaves": [],
                },
                {
                    "session": SESSION,
                    "uuid": uuid_of(7),
                    "label": "negative",
                    "leaves": [],
                },
            ],
        )
    )
    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_NAMES", str(wired(tmp_path, source)))
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"

    counts = audit(
        replace(
            options(out, paths=(log,), clock=StillClock()),
            questions=source,
            units=units,
        )
    )

    first, blocks = sent_requests(counts_folder)
    objecting, thanked, closing = records_of(out)
    first_names = [
        "object",
        *NINE,
        "restated_rule",
        "fixed_after",
        "objection",
        "too_terse",
    ]

    assert [len(first), len(blocks)] == [3, 1]
    assert {question_names(r) for r in first} == {
        (*(f"q{n}" for n in range(1, 13)), "q14", "q15")
    }
    assert {q["name"]: q["instructions"] for q in first[0]["questions"]}["q15"] == (
        TERSE_FIND
    )
    assert question_names(blocks[0]) == ("b0", "b1", "q13")
    assert [record.uuid for record in (objecting, thanked, closing)] == [
        uuid_of(3),
        uuid_of(5),
        uuid_of(7),
    ]
    assert [list(r.find.answers) for r in (thanked, closing)] == [first_names] * 2
    assert list(objecting.find.answers) == [
        *first_names,
        "target_span",
        "target_1",
        "fix_ai",
    ]
    assert [r.find.requests for r in (objecting, thanked, closing)] == [2, 1, 1]
    assert [r.positive for r in (objecting, thanked, closing)] == [True, False, False]
    assert (
        objecting.find.answers["objection"],
        objecting.find.answers["too_terse"],
    ) == (
        0.9,
        0.9,
    )
    assert objecting.find.answers["object"] == Chosen(
        choice="unsure",
        probabilities={"reply": 0.1, "artifact": 0.1, "none": 0.1, "unsure": 0.9},
    )
    assert (thanked.find.answers["object"], thanked.find.answers["objection"]) == (
        Chosen(
            choice="reply",
            probabilities={"reply": 0.9, "artifact": 0.1, "none": 0.1, "unsure": 0.1},
        ),
        0.1,
    )
    assert (counts.positives, counts.leaves) == (
        1,
        {**dict.fromkeys(NINE, 0), "too_terse": 1},
    )
    assert counts.choices == {
        "object": {"reply": 1, "artifact": 0, "none": 1, "unsure": 1},
        "fixed_after": {"yes": 0, "partial": 0, "ack": 0, "no": 0, "n-a": 3},
    }
    assert counts.run.measured == {
        "find": Measured(
            overall=Overall(question="objection"), leaves=[*NINE, "too_terse"]
        )
    }
    assert counts.run.block_gate == DEFAULT_BLOCK_GATE

    report = report_of(
        [SetRun("shape", 1, read_records(out / "records.jsonl"), units, counts)]
    )

    rows, find = rows_of(report)
    pushback = find["pushback"]
    terse = find["too_terse"]
    chosen = find["object"]
    assert isinstance(pushback, QuestionReport)
    assert isinstance(terse, QuestionReport)
    assert isinstance(chosen, ChoiceReport)
    assert rows == ["pushback", *NINE, "too_terse", "object", "fixed_after"]
    assert (pushback.positives, pushback.negatives, pushback.average_precision) == (
        1,
        2,
        1.0,
    )
    assert (terse.positives, terse.negatives, terse.average_precision) == (1, 2, 1.0)
    assert [(cls.value, cls.chosen) for cls in chosen.classes] == [
        ("reply", 1),
        ("artifact", 0),
        ("none", 1),
        ("unsure", 1),
    ]
    assert report.versions[0].mean_average_precision.model_dump() == {
        "leaves": 1,
        "mean": 1.0,
    }


def test_the_block_gate_is_a_probability_bar_on_the_declared_overall_held_on_resume(
    tmp_path: Path,
) -> None:
    """--block-gate is the probability of the find call's overall at or above which the block request goes, never a class chosen.

    Over the hand-written logs the reply class is 0.9 on the pushback turn and 0.1 on the four
    other answered turns, so a gate of 0.95 sends no block request, the default sends one and a
    gate of 0.05 sends five, the refused turn never.

    The gate is written on every record and the run record, and a rerun under another gate is
    refused by name where the same gate resumes with nothing left and writes counts.json again,
    with what the set measures on it; the plan, the report mode's over the folder's own records,
    reads the folder under the gate they carry.
    """

    runs = {}
    for name, gate in (("high", 0.95), ("default", DEFAULT_BLOCK_GATE), ("low", 0.05)):
        out = tmp_path / name
        runs[name] = audit(replace(options(out, clock=StillClock()), block_gate=gate))

    assert [runs[name].run.calls for name in ("high", "default", "low")] == [6, 7, 11]
    assert [r.find.requests for r in records_of(tmp_path / "high")] == [1] * 6
    assert [r.find.requests for r in records_of(tmp_path / "default")] == [
        2,
        1,
        1,
        1,
        1,
        1,
    ]
    assert [r.find.requests for r in records_of(tmp_path / "low")] == [2, 2, 2, 1, 2, 2]
    assert {r.block_gate for r in records_of(tmp_path / "low")} == {0.05}
    assert runs["low"].run.block_gate == 0.05
    assert [r.positive for r in records_of(tmp_path / "low")] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]

    out = tmp_path / "default"
    same = options(out, clock=StillClock())
    other = replace(same, block_gate=0.2)
    refusal = re.escape(
        "records.jsonl:1: written under another --block-gate: a new --out"
    )
    (out / "counts.json").unlink()

    with pytest.raises(ValueError, match=refusal):
        existing(other)
    assert plan(other) == plan(same)
    assert plan(same).units == 0
    again = audit(same)

    rerun = Counts.model_validate_json(
        (out / "counts.json").read_text(encoding="utf-8")
    )
    assert (again.turns, rerun.turns, rerun.run.calls) == (6, 6, 0)
    assert (rerun.run.measured, rerun.run.block_gate) == (
        PRODUCTION.texts.measured(),
        DEFAULT_BLOCK_GATE,
    )
    assert run_beside(out / "records.jsonl") == rerun


@pytest.mark.parametrize(
    ("unit", "place"),
    [
        ({**PUSHBACK, "label": "positive", "leaves": [PLANTED]}, "leaves.0"),
        (
            {
                **PUSHBACK,
                "label": "positive",
                "leaves": ["too_long"],
                "choices": {PLANTED: "none"},
            },
            "choices key 1 of 1, [key]",
        ),
        (
            {
                **PUSHBACK,
                "label": "positive",
                "leaves": ["too_long"],
                "choices": {"object": PLANTED},
            },
            "choices key 1 of 1",
        ),
    ],
    ids=[
        "a planted sentence as a leaf",
        "a planted sentence as a choice key",
        "a planted sentence as a class",
    ],
)
def test_a_planted_sentence_in_a_units_name_is_refused_at_the_contract_by_its_place(
    unit: dict[str, object], place: str, tmp_path: Path
) -> None:
    """A sentence where a leaf, a choice key or a class goes is outside the name's own contract: the units file is refused at its read, before the dry run holds it to the set.

    The line names the file, the line and the place, with the pattern's words and nothing of the
    sentence.
    """

    units = units_of(tmp_path, [json.loads(UNIT_LINES[0]), unit])

    with pytest.raises(FileRefusalError) as refusal:
        read_units(units)

    assert str(refusal.value).startswith(
        f"units.jsonl:2: {place}: String should match pattern "
    )
    assert PLANTED not in str(refusal.value)


@pytest.mark.parametrize(
    ("unit", "reason", "under_predicate"),
    [
        (
            {**PUSHBACK, "label": "positive", "leaves": ["too_lng"]},
            "leaves.0: names none of the set's measured leaves",
            "leaves.0: names none of the set's measured leaves",
        ),
        (
            {
                **PUSHBACK,
                "label": "positive",
                "leaves": ["too_long"],
                "choices": {"object": "none"},
            },
            "labelled positive with a class at choices key 1 of 1 the set reads the other way",
            None,
        ),
        (
            {
                **PUSHBACK,
                "label": "negative",
                "leaves": [],
                "choices": {"object": "reply"},
            },
            "labelled negative with a class at choices key 1 of 1 the set reads the other way",
            None,
        ),
        (
            {
                **PUSHBACK,
                "label": "positive",
                "leaves": ["too_long"],
                "choices": {"object": "replly"},
            },
            "choices key 1 of 1: names a class its question never offers",
            "choices key 1 of 1: names a class its question never offers",
        ),
        (
            {
                **PUSHBACK,
                "label": "positive",
                "leaves": ["too_long"],
                "choices": {"restated_rule": "none"},
            },
            "choices key 1 of 1: names no choice question of the set's find section",
            "choices key 1 of 1: names no choice question of the set's find section",
        ),
        (
            {
                **PUSHBACK,
                "label": "positive",
                "leaves": ["too_long"],
                "choices": {"fix_ai": "none"},
            },
            "choices key 1 of 1: names the block question, its classes numbered per turn, which no unit can label",
            "choices key 1 of 1: names the block question, its classes numbered per turn, which no unit can label",
        ),
    ],
    ids=[
        "a leaf outside the measured leaves",
        "a positive whose object is none",
        "a negative whose object is the reply",
        "a class the object question never offers",
        "a choice question the set lacks",
        "a label on the fix question",
    ],
)
def test_the_dry_run_holds_the_units_file_to_the_set_and_refuses_a_unit_off_it_by_place(
    unit: dict[str, object],
    reason: str,
    under_predicate: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The units file's names are the question set's, which the contract no longer holds them to: the dry run, with the set in hand, refuses each unit off the set before any walk or call.

    Each is refused by the leaf's index or the choice key's place, never by the name, which is the
    file's own.

    A leaf outside the find section's measured leaves, a class a choice question never offers, a
    choice question the set lacks, a label on the fix question, and a label at odds with the
    unit's class of the overall question.

    A typo'd leaf would otherwise be a silent leaf of no support, and a positive with the object
    none would count an overall miss and an object=none hit for one unit against one answer.
    The same file passes under a set whose overall is a yes-or-no question, which the object
    cannot contradict, apart from the names it still lacks.
    """

    units = units_of(tmp_path, [json.loads(UNIT_LINES[0]), unit])
    out = tmp_path / "out"
    read = read_units(units)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        *AUDIT_ARGV,
        str(LOGS),
        "--out",
        str(out),
        "--units",
        str(units),
        "--dry-run",
    ]
    predicate = question_source(written(tmp_path))

    with pytest.raises(ValueError) as refusal:
        plan(replace(options(out), units=read))
    with pytest.raises(SystemExit) as exit_code:
        args = build_parser().parse_args(argv)
        args.run(args)

    assert str(refusal.value) == f"unit {SESSION_ONE} {PUSHBACK['uuid']}: {reason}"
    assert str(exit_code.value) == f"audit run: {refusal.value}"
    assert PLANTED not in str(exit_code.value)
    assert "plan" not in capsys.readouterr().out
    assert not out.exists()
    assert plan(replace(options(out), units=read_units(UNITS))).units == 2
    reshaped = replace(options(out), units=read, questions=predicate)
    if under_predicate is None:
        assert plan(reshaped).units == 2
    else:
        with pytest.raises(ValueError) as still:
            plan(reshaped)
        assert str(still.value) == (
            f"unit {SESSION_ONE} {PUSHBACK['uuid']}: {under_predicate}"
        )
        assert PLANTED not in str(still.value)


def negative_unit(choices: dict[str, str]) -> dict[str, object]:
    """The log's objecting turn as a negative unit with `choices`, the one unit the report tests below list."""

    return {
        "session": SESSION,
        "uuid": uuid_of(3),
        "label": "negative",
        "leaves": [],
        "choices": choices,
    }


def recorded_under(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: bool
) -> tuple[list[AuditRecord], Counts, UnitsFile]:
    """The stand-in audit's records and run record under the production set, and the units file of the one negative unit labelled object=none, which the dry run accepts.

    The log's object markers are taken out, so the stand-in chooses the object's last class,
    none, and no turn is positive, so no record holds a block answer. With `refused` the
    objecting turn carries the stand-in's refusal marker, so its find call answers nothing.
    """

    log = log_of(tmp_path)
    text = re.sub(r"\[object=[a-z]+\]", "", log.read_text(encoding="utf-8"))
    if refused:
        text = text.replace("Too terse.", "Too terse. [refuse]")
    log.write_text(text, encoding="utf-8")
    labelled = read_units(units_of(tmp_path, [negative_unit({"object": "none"})]))
    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    run_options = replace(
        options(out, paths=(log,), clock=StillClock()), units=labelled
    )
    assert plan(run_options).units == 1
    audit(run_options)

    return records_of(out), run_beside(out / "records.jsonl"), labelled


@pytest.mark.parametrize(
    ("choices", "refused", "reason"),
    [
        ({"object": "unoffered"}, False, "names a class its question never offers"),
        ({"object": "unoffered"}, True, "names a class its question never offers"),
        (
            {"restated_rule": "none"},
            False,
            "names no choice question of the set's find section",
        ),
        (
            {"fix_ai": "none"},
            False,
            "names the block question, its classes numbered per turn, which no unit can label",
        ),
    ],
    ids=[
        "a class the find call never offers",
        "the same, the find call refused",
        "a question that is no choice question",
        "a label on the fix question with no block answer recorded",
    ],
)
def test_the_report_refuses_what_the_dry_run_refuses_against_the_find_calls_offer(
    choices: dict[str, str],
    refused: bool,
    reason: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A unit naming a class the find call never offers, no choice question of the set, or the fix question is refused by the report by the key's place as the dry run refuses it, against the offer counts.json declares."""

    records, counts, _ = recorded_under(tmp_path, monkeypatch, refused)
    off = read_units(units_of(tmp_path, [negative_unit(choices)]))

    with pytest.raises(ValueError) as refusal:
        report_of([SetRun("object", 1, records, off, counts)])

    assert all("fix_ai" not in record.find.answers for record in records)
    assert refused == all(record.find.answers["object"] is None for record in records)
    assert str(refusal.value) == (
        f"unit {SESSION} {uuid_of(3)}: choices key 1 of 1: {reason}"
    )
    assert PLANTED not in str(refusal.value)


def test_every_setting_holds_over_a_file_of_voided_records_and_a_flipped_positive_flag_is_refused(
    tmp_path: Path,
) -> None:
    """A file whose one record was voided still holds that record's block gate and threshold against a rerun, and a flipped positive flag is refused as a record the audit never writes.

    The checks over standing records alone let a voided file take any setting, and the counts
    trust the flag where the hits recompute it.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    lines = ONE.splitlines(keepends=True)
    log.write_bytes(b"".join(lines[:3]))
    run = options(out, paths=(log,), clock=StillClock())

    audit(run)
    log.write_bytes(
        b"".join(lines[:3]).replace(
            b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
        )
        + lines[3]
    )
    audit(run)

    records = out / "records.jsonl"
    kinds = [json.loads(line)["kind"] for line in records.read_text().splitlines()]
    assert (kinds, read_records(records)) == (["record", "voided"], [])
    refusals = [
        (
            replace(run, block_gate=0.2),
            "records.jsonl:1: written under another --block-gate: a new --out",
        ),
        (
            replace(run, threshold=0.6),
            "records.jsonl:1: written under another --threshold: a new --out",
        ),
    ]
    for changed, reason in refusals:
        with pytest.raises(ValueError, match=re.escape(reason)):
            existing(changed)
    assert plan(run).units == 1

    text = records.read_text(encoding="utf-8")
    flipped = text.replace('"positive":true', '"positive":false', 1)
    assert flipped != text
    records.write_text(flipped, encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "records.jsonl:1: a positive flag at odds with the find call's overall at its "
            "threshold, which the audit never writes"
        ),
    ):
        plan(run)


def test_the_contracts_hold_the_run_record_to_the_find_section_and_the_records_gate_to_a_probability() -> (
    None
):
    """The report reads its rows through run.measured by the find section, so a run record naming no section is refused where the schema sees a dict; a record's block gate and threshold are probabilities, so 1.5 is refused for either."""

    run = Counts.model_validate_json(EXPECTED_COUNTS).run.model_dump()
    record = AuditRecord.model_validate_json(EXPECTED_LINES[0]).model_dump()

    with pytest.raises(RefusalError) as refusal:
        Run.model_validate({**run, "measured": {}})
    assert refusal.value.kinds() == [("value_error", RunReason.NOT_FIND_ALONE)]
    assert refusal.value.problems() == [f"measured: {RunReason.NOT_FIND_ALONE}"]
    with pytest.raises(RefusalError, match="less than or equal to 1"):
        AuditRecord.model_validate({**record, "block_gate": 1.5})
    with pytest.raises(RefusalError, match="less than or equal to 1"):
        AuditRecord.model_validate({**record, "threshold": 1.5})
    assert Run.model_validate(run).measured == PRODUCTION.texts.measured()


def test_the_choice_counts_start_at_zero_for_every_class_the_set_offers_with_no_record_or_every_choice_refused() -> (
    None
):
    """counts.json keeps a zero per choice question of the first request and per class the set offers when no record was written or every choice was refused, so a reader finds the keys whatever the run saw."""

    run = Counts.model_validate_json(EXPECTED_COUNTS).run
    refused = AuditRecord.model_validate_json(EXPECTED_LINES[3])
    zeros = {
        "object": {"reply": 0, "artifact": 0, "none": 0},
        "fixed_after": {"yes": 0, "partial": 0, "ack": 0, "no": 0, "n-a": 0},
    }

    empty = counts_of(
        [], 0.5, None, "words", Evidence([], []), "store", run, PRODUCTION.texts.find
    )
    one_refused = counts_of(
        [refused],
        0.5,
        None,
        "words",
        Evidence([], []),
        "store",
        run,
        PRODUCTION.texts.find,
    )

    assert refused.find.answers["object"] is None
    assert (empty.choices, one_refused.choices) == (zeros, zeros)
    assert (empty.leaves, one_refused.turns) == (
        dict.fromkeys(run.measured["find"].leaves, 0),
        1,
    )

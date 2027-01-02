"""The loop's vocabulary: derived from the baseline set's find section, frozen in the loop at Round 0, and read from there by every consumer.

The derivation over the tests' hand-written set is the table its figures are computed over; a
set with an extra, a missing or a renamed leaf, or another overall, is read as it declares; the
locks and Round 0 must agree on it; and a loop over a set with an eleventh leaf plays every step with the leaf measured, listed, in the
brief and the error table, and required of every candidate.
"""

import argparse
import errno
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml
from helpers.audit import QUESTIONS_FILE
from helpers.denial import opens_denied
from helpers.tune import (
    LEAVES,
    OVERALL_CHOICE,
    given,
    loop_stub,
    pinned,
    question_set,
    set_of,
    synthetic,
    truths_of,
    write_audit,
    write_question_set,
    write_units,
)
from helpers.tune_loop import (
    FUNCTIONS,
    brief,
    first_round_gate,
    freeze,
    gate,
    lock_and_replay,
    locks_kwargs,
    loop_end_to_end,
    refused,
    round0_kwargs,
    round_zero,
    second_round,
    select,
    selftest,
    validate,
    validated,
    world,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.questions import Overall
from thirdviewbench.contracts.tune.brief import Bundle, ErrorTable, Validation
from thirdviewbench.contracts.tune.inputs import Vocabulary
from thirdviewbench.contracts.tune.locks import Locks
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.data.tune import access
from thirdviewbench.data.tune.constants import FIND, OVERALL, RESAMPLES, SEED
from thirdviewbench.data.tune.labeling.merge import main as merge_main
from thirdviewbench.data.tune.loop import read_loop, with_identity
from thirdviewbench.data.tune.round.brief import TEMPLATES_FILE
from thirdviewbench.data.tune.round.cli import run_rounds_status
from thirdviewbench.data.tune.score import measured_leaves_of
from thirdviewbench.data.tune.util import (
    read_lines,
    read_record,
    write_record,
)

# The vocabulary the hand-written set declares: the ten leaves in their order, the four auxiliary questions and the two of them that offer classes, under the object question's reply class.
TABLE = {
    "overall": {"question": "object", "choice": "reply"},
    "leaves": [
        "too_long",
        "said_twice",
        "wrong_device",
        "too_dense",
        "in_pieces",
        "point_last",
        "hard_words",
        "unmarked_guess",
        "many_questions",
        "restated_rule",
    ],
    "auxiliary": {
        "questions": ["fixed_after", "target_span", "target", "fix_ai"],
        "choices": ["fixed_after", "fix_ai"],
    },
}

# A set with a leaf past the ten, which the synthetic split measures.
ELEVEN = (*LEAVES, "eleventh")

# A set whose overall is another question and class than the object question's reply.
OTHER_OVERALL = ("subject", "reply_text")


def vocabulary_of_content(
    leaves: Sequence[str] = LEAVES,
    overall: tuple[str, str] = OVERALL_CHOICE,
    **changes: str,
) -> Vocabulary:
    """The vocabulary a hand-written set declares, under the leaves and overall given."""

    return access.vocabulary_of(
        set_of(question_set(leaves=leaves, overall=overall, **changes))
    )


def test_the_derivation_over_the_tests_set_is_its_table() -> None:
    """The loop's baseline is the tests' hand-written set, so the vocabulary it declares must be the table its figures are computed over, leaves, auxiliary questions and choices alike; a loop frozen over another table would score the wrong keys."""

    for path in [QUESTIONS_FILE]:
        derived = access.vocabulary_of(access.read_question_set(given(path)))

        assert derived.model_dump(mode="json") == TABLE, path.name


def test_an_extra_a_missing_and_a_renamed_leaf_are_read_as_the_set_declares_them(
    tmp_path: Path,
) -> None:
    """Each set is read as it declares its leaves, and a unit naming a leaf outside them is refused by unit.

    An eleventh leaf is listed and measured, a dropped leaf is not listed, a renamed leaf stands
    under its new name, the auxiliary questions are the four whatever the leaves, and the refusal
    carries no name.
    """

    renamed = ("overlong", *LEAVES[1:])
    by_leaves = {
        name: vocabulary_of_content(leaves=leaves)
        for name, leaves in (
            ("extra", ELEVEN),
            ("missing", LEAVES[:-1]),
            ("renamed", renamed),
        )
    }

    assert [list(v.leaves) for v in by_leaves.values()] == [
        list(ELEVEN),
        list(LEAVES[:-1]),
        list(renamed),
    ]
    assert {tuple(v.auxiliary.questions) for v in by_leaves.values()} == {
        tuple(TABLE["auxiliary"]["questions"])
    }

    reading = synthetic(1, units=48, leaves=ELEVEN)
    units = tmp_path / "units.jsonl"
    write_units(units, reading.truth, reading.sessions, reading.uuids)
    split = access.read_split(given(units), by_leaves["extra"])

    assert tuple(split.truth) == (OVERALL, *ELEVEN)
    assert measured_leaves_of(split.truth, ELEVEN)[-1] == "eleventh"
    assert (
        measured_leaves_of(split.truth, LEAVES[:-1])
        == measured_leaves_of(split.truth, ELEVEN)[:5]
    )
    with pytest.raises(
        ValueError,
        match=r"^units.jsonl: unit 1: names a leaf outside the loop's vocabulary$",
    ) as refusal:
        access.read_split(given(units), by_leaves["missing"])
    assert "eleventh" not in str(refusal.value)


def test_another_overall_question_and_class_is_read_as_the_set_and_the_run_declare_it(
    tmp_path: Path,
) -> None:
    """A set whose overall is the subject question's reply_text class: the vocabulary names it, the object question is gone from the auxiliary questions, and the reading's overall is P(subject = reply_text) as the run's measured overall declares."""

    sha = write_question_set(tmp_path / "set.yaml", overall=OTHER_OVERALL)
    vocabulary = access.vocabulary_of(
        access.read_question_set(given(tmp_path / "set.yaml"))
    )
    reading = synthetic(1, units=12)
    units = tmp_path / "units.jsonl"
    write_units(units, reading.truth, reading.sessions, reading.uuids, OTHER_OVERALL)
    records = write_audit(
        tmp_path / "run-1",
        reading=reading,
        sha=sha,
        chars={FIND: 1200},
        units=units,
        overall=OTHER_OVERALL,
    )
    split = access.read_split(given(units), vocabulary)
    audit = access.read_audit(given(records), split)

    find = access.reading_of(split, audit, FIND, vocabulary)

    assert vocabulary.overall == Overall(question="subject", choice="reply_text")
    assert vocabulary.auxiliary.questions == list(TABLE["auxiliary"]["questions"])
    assert np.array_equal(split.truth[OVERALL], reading.truth[OVERALL])
    assert find.probability[OVERALL] == pytest.approx(reading.probability[OVERALL])
    assert find.questions == (OVERALL, *LEAVES)


def test_locks_and_round_zero_disagreeing_on_the_vocabulary_are_refused_by_place(
    tmp_path: Path,
) -> None:
    """A locks record whose vocabulary is not the one the baseline set declares, a leaf dropped from it, makes Round 0 refuse by the record's name and the field, before it reads a split."""

    root = tmp_path / "work"
    built, loop_root, _ = round_zero(FUNCTIONS, root)
    locks_path = loop_root / "locks.json"
    document = json.loads(locks_path.read_text(encoding="utf-8"))
    document["vocabulary"]["leaves"] = document["vocabulary"]["leaves"][:-1]
    (loop_root / "loop.json").unlink()
    (loop_root / "round0.json").unlink()
    locks_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    assert (
        len(read_record(Locks, given(locks_path)).vocabulary.leaves) == len(LEAVES) - 1
    )
    with refused(
        FUNCTIONS,
        "round0",
        r"locks.json: vocabulary: is not the one the baseline set declares",
    ):
        FUNCTIONS.steps.round0(
            root=loop_root,
            baseline=built["sets"]["baseline"][0],
            val=built["runs"]["baseline"]["val"],
            sealed_units=built["units"]["sealed"],
            templates=TEMPLATES_FILE,
        )


def test_an_os_error_in_either_reader_is_refused_by_the_name_as_handed_and_the_errno_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OS error in either reader is one refusal by the name the reader was handed and the errno's kind.

    On the set file's bytes, on the loop record's bytes, or on a file the loop pins: never the
    system's own words, which a library may fill with a path, and never a traceback.
    """

    folder = tmp_path / "loop"
    folder.mkdir()
    round0 = folder / "round0.json"
    round0.write_text("{}\n", encoding="utf-8")
    loop = with_identity(
        loop_stub(
            truths_of(48), folder=folder, resamples=RESAMPLES, seed=SEED
        ).model_copy(update={"round0": pinned(round0)})
    )
    write_record(folder / "loop.json", loop)
    write_question_set(tmp_path / "set.yaml")
    assert read_loop(given(folder / "loop.json")) == loop
    read_bytes = Path.read_bytes

    def planted(*names: str) -> None:
        def chosen(path: Path) -> bool:
            return path.name in names if names else path.is_relative_to(tmp_path)

        def failing(self: Path) -> bytes:
            if chosen(self):
                raise OSError(errno.EACCES, "planted strerror text", str(self))

            return read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", failing)
        opens_denied(
            monkeypatch,
            lambda path: (
                OSError(errno.EACCES, "planted strerror text", str(path))
                if chosen(path)
                else None
            ),
        )

    planted()
    with pytest.raises(ValueError, match=r"^set\.yaml: Permission denied$") as on_set:
        access.read_question_set(given(tmp_path / "set.yaml"))
    with pytest.raises(ValueError, match=r"^loop\.json: Permission denied$") as on_loop:
        read_loop(given(folder / "loop.json"))
    planted("baseline.yaml")
    with pytest.raises(
        ValueError, match=r"^loop\.json: the baseline question set: Permission denied$"
    ) as on_pin:
        read_loop(given(folder / "loop.json"))

    for refusal in (on_set, on_loop, on_pin):
        assert "planted" not in str(refusal.value)
        assert str(tmp_path) not in str(refusal.value)


def test_validate_names_a_candidate_given_through_a_symlink_by_the_name_as_given(
    tmp_path: Path,
) -> None:
    """A candidate whose overall class moved, given through a symlink, is refused by the link's name as the argument gave it, never by the target's, since the place is taken before any resolution."""

    root = tmp_path / "work"
    built, loop_root, loop = round_zero(FUNCTIONS, root)
    out = root / "out"
    out.mkdir()
    selftest(FUNCTIONS, loop, built)
    brief(FUNCTIONS, loop, built, out, "baseline")
    content = question_set()
    content[FIND]["overall"]["choice"] = "artifact"
    target = root / "sets" / "stored-name.yaml"
    target.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    link = root / "sets" / "given.yaml"
    link.symlink_to(target)
    tags = root / "tags.json"
    tags.write_text(json.dumps({"clauses": {}}), encoding="utf-8")

    with refused(
        FUNCTIONS,
        "validate",
        r"given\.yaml: find\.overall: is not the loop's frozen overall question and class$",
    ) as refusal:
        FUNCTIONS.steps.validate(
            loop=loop,
            baseline=built["sets"]["baseline"][0],
            candidate=link,
            tags=tags,
        )

    assert "stored-name" not in str(refusal.value)
    assert not (loop_root / "rounds" / "1" / FIND / "validations").exists()


def stored_loop(tmp_path: Path, baseline_name: str | None = None) -> tuple[Path, Path]:
    """A readable loop written as stored-loop.json under tmp_path/loop with a symlink given-loop.json beside it: the link as the argument gives it, and the loop's pinned baseline set, pinned under `baseline_name` when one is given."""

    folder = tmp_path / "loop"
    folder.mkdir()
    round0 = folder / "round0.json"
    round0.write_text("{}\n", encoding="utf-8")
    loop = loop_stub(
        truths_of(48), folder=folder, resamples=RESAMPLES, seed=SEED
    ).model_copy(update={"round0": pinned(round0)})
    if baseline_name is not None:
        baseline = loop.baseline.model_copy(
            update={"path": str(Path(loop.baseline.path).with_name(baseline_name))}
        )
        loop = loop.model_copy(update={"baseline": baseline})
    loop = with_identity(loop)
    write_record(folder / "stored-loop.json", loop)
    given = folder / "given-loop.json"
    given.symlink_to(folder / "stored-loop.json")

    return given, Path(loop.baseline.path)


def exit_line(run: Callable[[], object]) -> str:
    """The one line a leaf exits with."""

    with pytest.raises(SystemExit) as caught:
        run()

    return str(caught.value)


def renamed_leaf(value: object, before: str, after: str) -> object:
    """The document with every string value equal to `before` replaced by `after`, through every mapping and list."""

    if isinstance(value, dict):
        return {key: renamed_leaf(item, before, after) for key, item in value.items()}

    if isinstance(value, list):
        return [renamed_leaf(item, before, after) for item in value]

    return after if value == before else value


def test_a_loop_given_through_a_symlink_is_named_as_given_when_its_baseline_is_unreadable(
    tmp_path: Path,
) -> None:
    """The Frame reads the loop by the name the argument gave: rounds status ends on the given name and the errno's kind, never the link's target or the stored name.

    The pinned baseline is a file the system refuses to look at, its name over the system's
    length, a denial the kernel keeps for root too.
    """

    given, _ = stored_loop(tmp_path, "b" * 300 + ".yaml")
    args = build_parser().parse_args(
        ["audit", "tune", "round", "rounds", "status", "--loop", str(given)]
    )

    line = exit_line(lambda: args.run(args))

    assert line == (
        "audit tune round rounds status: given-loop.json: the baseline question set: "
        "File name too long"
    )
    assert "stored-loop" not in line and str(tmp_path) not in line


def test_a_replay_given_through_a_symlink_is_named_as_given_in_the_vocabulary_refusal(
    tmp_path: Path,
) -> None:
    """The curve leaf names a replay record that names a leaf outside the vocabulary by the argument's own name, the link's, never the stored target's."""

    root = tmp_path / "work"
    loop_end_to_end(FUNCTIONS, root)
    loop = root / "loop" / "loop.json"
    document = json.loads((root / "loop" / "replay.json").read_text(encoding="utf-8"))
    stored = root / "out" / "stored-replay.json"
    stored.write_text(
        json.dumps(renamed_leaf(document, "too_long", "unlisted"), indent=2) + "\n",
        encoding="utf-8",
    )
    given = root / "out" / "given-replay.json"
    given.symlink_to(stored)
    argv = [
        "audit",
        "tune",
        "report",
        "curve",
        "--loop",
        str(loop),
        "--replay",
        str(given),
    ]

    line = exit_line(
        lambda: build_parser().parse_args(argv).run(build_parser().parse_args(argv))
    )

    assert line.startswith("audit tune report curve: given-replay.json: leaf name ")
    assert line.endswith(" is outside the loop's vocabulary")
    assert "stored-replay" not in line and "unlisted" not in line


def test_the_merge_names_a_symlinked_loop_as_given_and_its_baseline_by_its_place(
    tmp_path: Path,
) -> None:
    """Under --vocabulary through a symlink, the loop is named as given and its baseline by its role.

    A baseline whose bytes changed or that is gone is refused by the loop's given name and the
    set's role: never the stored names, never the system's words.
    """

    given, baseline = stored_loop(tmp_path)
    batch = tmp_path / "units-x.jsonl"
    batch.write_text(
        '{"session": "11111111-1111-4111-8111-111111111111", "uuid": "00000000-0000-4000-8000-000000000001", "label": "", "leaves": []}\n',
        encoding="utf-8",
    )
    kept = baseline.read_bytes()
    argv = ["--vocabulary", str(given), "--batch", str(batch), "--families", str(batch)]

    def merge(out: str) -> str:
        return exit_line(lambda: merge_main([*argv, "--out", str(tmp_path / out)]))

    baseline.write_bytes(kept + b"# changed\n")
    moved = merge("moved")
    baseline.unlink()
    gone = merge("gone")
    baseline.write_bytes(kept)

    assert (moved, gone) == (
        "merge: given-loop.json: the baseline question set has moved from the pinned sha256",
        "merge: given-loop.json: the baseline question set is gone",
    )
    assert not any(
        word in line
        for line in (moved, gone)
        for word in ("stored-loop", baseline.name, str(tmp_path))
    )


def test_the_loop_read_names_the_loop_as_given_and_the_errno_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read of the loop record runs on the path as given: with the reader's open raising an OS error carrying planted words and a planted path, rounds status ends on the given name and the errno's kind alone."""

    given, _ = stored_loop(tmp_path)

    opens_denied(
        monkeypatch,
        lambda path: (
            OSError(errno.EACCES, "planted words", "planted path")
            if path.is_relative_to(tmp_path)
            else None
        ),
    )
    line = exit_line(lambda: run_rounds_status(argparse.Namespace(loop=given)))
    monkeypatch.undo()

    assert line == "audit tune round rounds status: given-loop.json: Permission denied"
    assert "planted" not in line and "stored-loop" not in line


def test_rounds_append_refuses_a_gate_naming_a_leaf_outside_the_vocabulary_before_writing(
    tmp_path: Path,
) -> None:
    """A gate record naming a leaf outside the vocabulary is refused at append, so a round no later command could read is never logged.

    The measured leaf renamed to an unlisted name is refused by the file's name and the name's
    position with nothing logged; restored, the round appends and the next command reads it.
    """

    root = tmp_path / "work"
    built, loop_root, loop = round_zero(FUNCTIONS, root)
    out = root / "out"
    out.mkdir()
    selftest(FUNCTIONS, loop, built)
    brief(FUNCTIONS, loop, built, out, "baseline")
    validated(FUNCTIONS, loop, built, loop_root)
    select(FUNCTIONS, loop, built, "baseline", ["better"])
    gate(FUNCTIONS, loop, built, "baseline", "better")
    gate_file = loop_root / "rounds" / "1" / FIND / "gate.json"
    kept = gate_file.read_bytes()
    document = json.loads(kept)
    score = document["reading"]["candidate_val"]["val"]["views"][0]
    renamed = score["measured_leaves"][0]
    score["measured_leaves"][0] = "unlisted"
    for row in score["leaves"]:
        if row["leaf"] == renamed:
            row["leaf"] = "unlisted"
    gate_file.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    with refused(
        FUNCTIONS,
        "rounds append",
        r"gate.json: leaf name \d+ is outside the loop's vocabulary",
    ) as refusal:
        FUNCTIONS.steps.rounds_append(loop=loop)

    assert "unlisted" not in str(refusal.value)
    assert not (loop_root / "rounds.jsonl").exists()
    gate_file.write_bytes(kept)
    FUNCTIONS.steps.rounds_append(loop=loop)
    FUNCTIONS.steps.rounds_status(loop=loop)
    assert len(read_lines(RoundRecord, given(loop_root / "rounds.jsonl"))) == 1


def test_a_loop_over_a_set_with_an_eleventh_leaf_plays_every_step_with_the_leaf_in(
    tmp_path: Path,
) -> None:
    """Over a set declaring eleven leaves the loop freezes eleven and plays every step with the eleventh in.

    Val measures it, the error table has one row more, the brief's $leaves names it by its
    position after the --questions file's ten, a candidate that drops it fails the leaves check at leaf 11,
    and the rounds, the lock, the replay and the curve play through.
    """

    root = tmp_path / "work"
    built = world(root, leaves=ELEVEN)
    loop_root = root / "loop"
    loop = loop_root / "loop.json"
    FUNCTIONS.steps.locks(**locks_kwargs(loop_root, built))
    FUNCTIONS.steps.round0(**round0_kwargs(built, loop_root))
    frozen = read_record(Loop, given(loop))

    assert list(frozen.vocabulary.leaves) == list(ELEVEN)
    assert frozen.splits["val"].measured_leaves[FIND][-1] == "eleventh"
    assert (
        read_record(Locks, given(loop_root / "locks.json")).vocabulary
        == frozen.vocabulary
    )

    out = root / "out"
    out.mkdir()
    selftest(FUNCTIONS, loop, built)
    dropped = root / "sets" / "dropped.yaml"
    built["sets"]["dropped"] = (dropped, write_question_set(dropped))
    brief(FUNCTIONS, loop, built, out, "baseline")
    passing = validated(FUNCTIONS, loop, built, loop_root)
    attempt = validate(
        FUNCTIONS,
        loop,
        built,
        loop_root,
        1,
        ("baseline", "dropped"),
        ("find.questions.eleventh",),
    )
    select(FUNCTIONS, loop, built, "baseline", ["better"])
    bundle_dir = loop_root / "rounds" / "1" / "bundle"
    table = read_record(ErrorTable, given(bundle_dir / "error_table.json"))
    brief_text = (bundle_dir / FIND / "proposer.md").read_text(encoding="utf-8")
    verdict = read_record(Validation, given(attempt))
    leaves_check = next(
        c for c in verdict.checks if c.name == "canonical leaves active"
    )

    assert len(table.rows) == len(ELEVEN) + 1
    assert table.rows[-1].question == "eleventh"
    assert f"{', '.join(LEAVES)}, leaf 11" in brief_text
    assert "eleventh" not in brief_text
    assert not verdict.valid
    assert [(p.position, p.fault) for p in leaves_check.problems] == [
        (11, "a canonical leaf is not measured or not asked as a yes-or-no question")
    ]
    assert read_record(Bundle, given(bundle_dir / "bundle.json")).round == 1

    first_round_gate(FUNCTIONS, loop, built, loop_root, passing)
    second_round(FUNCTIONS, loop, built, loop_root, out)
    freeze(FUNCTIONS, loop, built, loop_root, out)
    lock_and_replay(FUNCTIONS, loop, built, loop_root, out)

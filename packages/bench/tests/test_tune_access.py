"""The access layer against hand-written records, units and question set files in the audit's shape.

Every listed unit scored, a missing record, a refusal and a never-asked key at 0.0, the overall
read through the run's measured overall, every run read for a named file on a named split with
its hashes checked before a record is read, and the refusals by file and turn.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from helpers.audit import QUESTIONS
from helpers.tune import (
    LEAVES,
    PROMPTS_SHA,
    SESSIONS,
    given,
    question_set,
    set_of,
    synthetic,
    write_audit,
    write_question_set,
    write_runs,
    write_units,
)

from thirdviewbench.contracts.questions import OVERALL as LIBRARY_OVERALL
from thirdviewbench.contracts.tune.loop import SplitRecord
from thirdviewbench.contracts.tune.words import SplitName
from thirdviewbench.data.tune import access
from thirdviewbench.data.tune.constants import FIND, OVERALL, SECTIONS
from thirdviewbench.data.tune.util import sha256_of, sha256_of_text

CHARS: dict[str, int] = {FIND: 1200}

# The vocabulary of the hand-written set, as a loop would freeze it.
VOCABULARY = access.vocabulary_of(set_of(question_set()))


def frozen_of(name: SplitName, units: Path, truth: dict) -> SplitRecord:
    """The split as a loop would freeze it, off the units file written."""

    return SplitRecord(
        name=name,
        units=str(units),
        units_sha256=sha256_of(units),
        count=int(truth[OVERALL].size),
        sessions=len(set(SESSIONS)),
        sessions_sha256=sha256_of_text("\n".join(sorted(set(SESSIONS)))),
        positives=int(truth[OVERALL].sum()),
        measured_leaves={FIND: []},
    )


def world(tmp_path: Path) -> dict:
    """A question set, a units file of 12 units and one audit over them, unit 5 unrecorded, unit 1's object question refused."""

    sha = write_question_set(tmp_path / "set.yaml")
    reading = synthetic(1, units=12)
    units = tmp_path / "units.jsonl"
    write_units(units, reading.truth, reading.sessions, reading.uuids)
    records = write_audit(
        tmp_path / "run-1",
        reading=reading,
        sha=sha,
        chars=CHARS,
        units=units,
        skip=(5,),
    )
    lines = [
        json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()
    ]
    lines[1]["find"]["answers"]["object"] = None
    records.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    file = access.candidate_file("baseline", given(tmp_path / "set.yaml"))

    return {
        "sha": sha,
        "reading": reading,
        "units": units,
        "records": records,
        "file": file,
        "frozen": frozen_of("random", units, reading.truth),
    }


def test_the_split_carries_the_labels_truth_per_question_and_refuses_an_unknown_leaf(
    tmp_path: Path,
) -> None:
    """The overall from the label, each leaf from the unit's leaves, over the file's units in order, with its sha256; a unit naming a leaf outside the loop's vocabulary is refused by file and unit."""

    built = world(tmp_path)

    split = access.read_split(given(built["units"]), VOCABULARY)

    assert split.count == 12
    assert split.positives == 3
    assert split.sha256 == sha256_of(built["units"])
    assert np.array_equal(split.truth[OVERALL], built["reading"].truth[OVERALL])
    assert np.array_equal(split.truth["too_long"], built["reading"].truth["too_long"])
    assert split.sessions[:2] == SESSIONS[:2]

    lines = built["units"].read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["leaves"].append("nonsense")
    lines[0] = json.dumps(first)
    built["units"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"units.jsonl: unit 1: names a leaf outside the loop's vocabulary",
    ) as refusal:
        access.read_split(given(built["units"]), VOCABULARY)
    assert "nonsense" not in str(refusal.value)
    assert SESSIONS[0] not in str(refusal.value)


def test_a_reading_scores_every_listed_unit_with_the_missing_and_refused_at_zero(
    tmp_path: Path,
) -> None:
    """Unit 5 has no record and unit 1 a refused object answer: both score 0.0 and stay in; the overall is the object question's reply probability, each leaf its own probability."""

    built = world(tmp_path)
    split = access.read_split(given(built["units"]), VOCABULARY)
    audit = access.read_audit(given(built["records"]), split)

    find = access.reading_of(split, audit, FIND, VOCABULARY)

    expected = built["reading"]
    kept = [index for index in range(12) if index not in (1, 5)]
    assert find.probability[OVERALL][kept] == pytest.approx(
        expected.probability[OVERALL][kept]
    )
    assert find.probability[OVERALL][[1, 5]].tolist() == [0.0, 0.0]
    assert find.answered[OVERALL][[1, 5]].tolist() == [False, False]
    assert find.answered[OVERALL][kept].all()
    assert find.probability["restated_rule"][1] == pytest.approx(
        expected.probability["restated_rule"][1]
    )
    assert find.probability["too_long"][5] == 0.0
    assert not find.answered["too_long"][5]
    assert find.questions == (OVERALL, *LEAVES)
    assert len(audit.by_turn) == 11
    assert audit.files.records.sha256 == sha256_of(built["records"])


def test_a_run_is_checked_against_its_split_and_its_set_before_a_record_is_read(
    tmp_path: Path,
) -> None:
    """Each refused by file, none read as zeros.

    A missing records file beside sound counts, an empty one, counts naming no units file or
    another, a record asked under another version than counts.json says, and a run asked under
    another set than the named file.
    """

    built = world(tmp_path)
    split = access.read_split(given(built["units"]), VOCABULARY)
    counts = built["records"].with_name("counts.json")
    content = json.loads(counts.read_text(encoding="utf-8"))

    def with_counts(update: dict) -> None:
        changed = json.loads(counts.read_text(encoding="utf-8"))
        changed["run"].update(update)
        counts.write_text(json.dumps(changed), encoding="utf-8")

    with_counts({"units": {"sha256": "ff" * 32, "count": 12}})
    with pytest.raises(
        ValueError, match="the run covered another units file than the split's"
    ) as refused:
        access.read_audit(given(built["records"]), split)
    assert "ffff" not in str(refused.value)
    assert split.sha256[:8] not in str(refused.value)

    with_counts({"units": None})
    with pytest.raises(ValueError, match="the run covered no units file"):
        access.read_audit(given(built["records"]), split)

    counts.write_text(json.dumps(content), encoding="utf-8")
    lines = [
        json.loads(line)
        for line in built["records"].read_text(encoding="utf-8").splitlines()
    ]
    lines[0]["questions_sha256"] = "9" * 64
    built["records"].write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    with pytest.raises(
        ValueError,
        match=r"^records\.jsonl: entry 1: asked under another questions file or prompts file than counts\.json says$",
    ):
        access.read_audit(given(built["records"]), split)

    lines[0]["questions_sha256"] = built["sha"]
    lines[0]["prompts_sha256"] = "f" * 64
    built["records"].write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    with pytest.raises(
        ValueError,
        match=r"^records\.jsonl: entry 1: asked under another questions file or prompts file than counts\.json says$",
    ):
        access.read_audit(given(built["records"]), split)

    built["records"].write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=r"records.jsonl: holds no record"):
        access.read_audit(given(built["records"]), split)

    built["records"].unlink()
    with pytest.raises(ValueError, match=r"records.jsonl: no such records file"):
        access.read_audit(given(built["records"]), split)

    other_sha = write_question_set(
        tmp_path / "other.yaml", find__questions__too_long="Too long?"
    )
    other_run = write_audit(
        tmp_path / "run-2",
        reading=built["reading"],
        sha=other_sha,
        chars=CHARS,
        units=built["units"],
    )
    with pytest.raises(
        ValueError,
        match=r"the run was asked under another questions file than the one it is read for",
    ):
        access.require_asked_under(
            access.read_audit(given(other_run), split), built["file"]
        )


def test_a_runs_record_loads_for_one_file_on_one_frozen_split(tmp_path: Path) -> None:
    """Two runs read as two readings with their hashes; the characters come from counts.json; another frozen split, one file listed twice under two spellings, no run at all, and runs under two sets are each refused by the Runs record."""

    built = world(tmp_path)
    second_run = write_audit(
        tmp_path / "run-2",
        reading=built["reading"],
        sha=built["sha"],
        chars=CHARS,
        units=built["units"],
    )
    runs = write_runs(
        tmp_path / "runs.json", built["units"], [built["records"], second_run]
    )

    loaded = access.load_runs(
        given(runs), built["frozen"].units_sha256, built["file"], VOCABULARY
    )

    assert [reading.view for reading in loaded.readings[FIND]] == [FIND, FIND]
    assert set(loaded.readings) == {FIND}
    assert loaded.chars == CHARS
    assert loaded.questions_sha256 == built["sha"]
    assert loaded.models == ("example-model",)
    assert [run.records.sha256 for run in loaded.files[FIND]] == [
        sha256_of(built["records"]),
        sha256_of(second_run),
    ]
    assert loaded.files[FIND][1].counts.sha256 == sha256_of(
        second_run.with_name("counts.json")
    )

    with pytest.raises(
        ValueError, match=r"^runs.json: names a units file of another hash$"
    ):
        access.load_runs(given(runs), "ff" * 32, built["file"], VOCABULARY)

    twice = tmp_path / "twice.json"
    twice.write_text(
        json.dumps(
            {
                "units": "units.jsonl",
                "records": {
                    FIND: [
                        str(tmp_path / "run-1" / "records.jsonl"),
                        str(tmp_path / "run-1" / ".." / "run-1" / "records.jsonl"),
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"twice.json: records.find lists a file twice"
    ):
        access.load_runs(
            given(twice), built["frozen"].units_sha256, built["file"], VOCABULARY
        )

    empty = tmp_path / "empty.json"
    empty.write_text(
        json.dumps({"units": "units.jsonl", "records": {}}), encoding="utf-8"
    )
    with pytest.raises(
        ValueError,
        match=r"empty.json: records: names other runs than the find call's",
    ):
        access.load_runs(
            given(empty), built["frozen"].units_sha256, built["file"], VOCABULARY
        )

    other_sha = write_question_set(
        tmp_path / "other.yaml", find__questions__too_long="Too long?"
    )
    third_run = write_audit(
        tmp_path / "run-3",
        reading=built["reading"],
        sha=other_sha,
        chars=CHARS,
        units=built["units"],
    )
    mixed = write_runs(
        tmp_path / "mixed.json", built["units"], [built["records"], third_run]
    )
    with pytest.raises(
        ValueError,
        match=r"the run was asked under another questions file than the one it is read for",
    ):
        access.load_runs(
            given(mixed), built["frozen"].units_sha256, built["file"], VOCABULARY
        )


def test_a_units_file_given_as_a_runs_record_is_refused_by_suffix_and_an_array_by_its_document(
    tmp_path: Path,
) -> None:
    """Codex's mistaken argument: a units file, by its .jsonl suffix, is refused as a Runs record by path before a line of it is parsed, and a .json file holding an array is read and refused by the document step as no JSON object."""

    built = world(tmp_path)
    with pytest.raises(
        ValueError,
        match=r"units.jsonl: a Runs record is a .json file, which this is not",
    ):
        access.run_paths(given(built["units"]))

    listed = tmp_path / "listed.json"
    listed.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"^listed.json: no JSON object$",
    ):
        access.run_paths(given(listed))


def test_runs_under_different_characters_are_refused_by_file(tmp_path: Path) -> None:
    """One Runs record holds one question set's runs; a run whose counts carry other question texts is named."""

    built = world(tmp_path)
    longer = write_audit(
        tmp_path / "run-long",
        reading=built["reading"],
        sha=built["sha"],
        chars={FIND: 1300},
        units=built["units"],
    )
    runs = write_runs(
        tmp_path / "runs.json", built["units"], [built["records"], longer]
    )

    with pytest.raises(
        ValueError,
        match=r"^runs\.json: lists runs asked under different question texts",
    ):
        access.load_runs(
            given(runs), built["frozen"].units_sha256, built["file"], VOCABULARY
        )


def test_runs_under_different_prompts_files_are_refused_by_file(tmp_path: Path) -> None:
    """One Runs record holds one prompts file's runs: a run whose records and counts carry another prompts hash, consistent with each other, is named when the runs are combined."""

    built = world(tmp_path)
    other = write_audit(
        tmp_path / "run-other",
        reading=built["reading"],
        sha=built["sha"],
        chars={FIND: 1200},
        units=built["units"],
    )
    for path in (other, other.with_name("counts.json")):
        text = path.read_text(encoding="utf-8")
        assert PROMPTS_SHA in text
        path.write_text(text.replace(PROMPTS_SHA, "f" * 64), encoding="utf-8")
    runs = write_runs(tmp_path / "runs.json", built["units"], [built["records"], other])

    with pytest.raises(
        ValueError,
        match=r"^runs\.json: lists runs asked under different prompts files",
    ):
        access.load_runs(
            given(runs), built["frozen"].units_sha256, built["file"], VOCABULARY
        )


def test_a_question_set_file_reads_whole_with_its_sha256_in_the_format_of_the_library(
    tmp_path: Path,
) -> None:
    """The section's overall, leaves, questions and choices, and the file's hash as the log names it; a path outside the format's suffix is refused before the library reads it."""

    sha = write_question_set(tmp_path / "set.yaml")

    read = access.read_question_set(given(tmp_path / "set.yaml"))
    named = access.candidate_file("x", given(tmp_path / "set.yaml"))

    assert read.sha256 == sha
    assert set(read.sections) == {FIND}
    assert read.sections[FIND].overall_question == "object"
    assert read.sections[FIND].overall_choice == "reply"
    assert read.sections[FIND].leaves == LEAVES
    assert set(read.sections[FIND].choices) == {"object", "fixed_after", "fix_ai"}
    assert named.sha256 == sha
    (tmp_path / "set.json").write_text('{"find": {}}\n', encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"set.json: a question set file is .yaml, the library's format",
    ):
        access.read_question_set(given(tmp_path / "set.json"))


def test_the_library_names_the_constants_lean_on_agree() -> None:
    """The reading keys its overall by the report's name, and the pure modules' sections are the library's set's; a drift in either would score the wrong key or the wrong section."""

    assert LIBRARY_OVERALL == OVERALL
    assert set(QUESTIONS.texts.sections()) == set(SECTIONS)


def test_a_wrong_units_file_is_refused_by_its_hash_before_a_label_is_parsed(
    tmp_path: Path,
) -> None:
    """Codex's case: a Tune Runs record pointing at another split's units file, one with an unknown leaf, is refused by hash alone, with no session, unit or leaf in the message."""

    built = world(tmp_path)
    other = tmp_path / "other-units.jsonl"
    lines = built["units"].read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["leaves"].append("nonsense")
    other.write_text(
        "\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8"
    )
    runs = write_runs(tmp_path / "other.json", other, [built["records"]])

    with pytest.raises(
        ValueError, match=r"^other.json: names a units file of another hash$"
    ) as refusal:
        access.load_runs(
            given(runs), built["frozen"].units_sha256, built["file"], VOCABULARY
        )

    assert "nonsense" not in str(refusal.value)
    assert SESSIONS[0] not in str(refusal.value)

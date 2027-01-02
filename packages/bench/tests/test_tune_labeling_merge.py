"""Tests of merge.py over hand-written family files: example sessions and uuids, no real id, no session text, the vocabulary from a hand-written set under --questions."""

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from helpers.contracts import place_among
from helpers.denial import no_descriptor_left
from helpers.tune import (
    loop_stub,
    pinned,
    truths_of,
    write_question_set,
)

from thirdviewbench.data.tune.constants import RESAMPLES, SEED
from thirdviewbench.data.tune.labeling.merge import (
    LOOP,
    QUESTIONS,
    FamilyRow,
    fleiss_kappa,
    main,
    majority_label,
    majority_of,
    read_vocabulary,
)
from thirdviewbench.data.tune.loop import with_identity
from thirdviewbench.data.tune.util import write_record

# One example session, and example uuids numbered from 1.
SESSION = "11111111-1111-4111-8111-111111111111"

# A change to one family's rows that makes the file refused.
Edit = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]

# The choice sets the rows below give, REPLY_FIXED_REVERSED being REPLY_FIXED with its keys in the other order, as a family may write it.
REPLY_FIXED = {"object": "reply", "fixed_after": "yes"}
REPLY_FIXED_REVERSED = {"fixed_after": "yes", "object": "reply"}
REPLY_PARTIAL = {"object": "reply", "fixed_after": "partial"}
NONE = {"object": "none"}

# The leaf vocabulary in its order, as agreement.json and the counts list it.
LEAVES = [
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
]

# A sentence in an id's slot, which a refusal must never print.
SENTENCE = "a hand-written sentence that must never print"

# The unions the QUEUED scenario's two queued units get.
UNION_1 = ["too_long", "too_dense", "hard_words"]
UNION_2 = ["said_twice", "point_last"]


def uuid_of(number: int) -> str:
    """The example uuid of unit `number`."""

    return f"00000000-0000-4000-8000-{number:012d}"


def row(
    number: int,
    label: str,
    reason: str,
    leaves: list[str] | None = None,
    choices: dict[str, str] | None = None,
    confidence: int = 3,
) -> dict[str, Any]:
    """A family row for unit `number`, the choices key present only when given."""

    written: dict[str, Any] = {
        "session": SESSION,
        "uuid": uuid_of(number),
        "label": label,
        "leaves": leaves or [],
    }
    if choices is not None:
        written["choices"] = choices
    written["confidence"] = confidence
    written["reason"] = reason

    return written


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write `rows` as JSON Lines."""

    path.write_text("".join(json.dumps(line) + "\n" for line in rows), encoding="utf-8")


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The JSON Lines of `path`, parsed, the rows split at the newline alone."""

    lines = path.read_text(encoding="utf-8").split("\n")

    return [json.loads(line) for line in lines if line]


def sha256_of(path: Path) -> str:
    """The sha256 of the file at `path`."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def questions(folder: Path) -> list[str]:
    """The --questions flag over the hand-written set written under `folder`, the ten leaves and the object question's reply class as the overall."""

    path = folder / "set.yaml"
    write_question_set(path)

    return ["--questions", str(path)]


def write_batch(folder: Path, count: int, name: str = "units-x.jsonl") -> Path:
    """The batch's unlabeled units file for units 1 to `count`, with placeholder label fields."""

    path = folder / name
    write_lines(
        path,
        [
            {"session": SESSION, "uuid": uuid_of(number), "label": "", "leaves": []}
            for number in range(1, count + 1)
        ],
    )

    return path


def write_families(
    folder: Path, families: dict[str, list[dict[str, Any]]]
) -> list[Path]:
    """One file per family under `folder`, named by the family."""

    paths = []
    for family, rows in families.items():
        path = folder / f"{family}.jsonl"
        write_lines(path, rows)
        paths.append(path)

    return paths


# The scenarios call row(), so they sit below it rather than in the constants block.
# Five units: unanimous positive, 2-1 positive, 2-1 negative whose two negatives split on fixed_after and so keep no choices, unanimous negative, unanimous negative without choices.
SETTLED = {
    "claude": [
        row(1, "positive", "names_fault", ["too_long", "hard_words"], REPLY_FIXED),
        row(2, "positive", "names_fault", ["said_twice"], REPLY_FIXED, 2),
        row(
            3,
            "negative",
            "artifact",
            choices={"object": "artifact", "fixed_after": "yes"},
        ),
        row(4, "negative", "acknowledgment", choices=NONE),
        row(5, "negative", "substance"),
    ],
    "codex": [
        row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED, 2),
        row(2, "positive", "rule_reask", ["said_twice", "restated_rule"], REPLY_FIXED),
        row(
            3,
            "negative",
            "artifact",
            choices={"object": "artifact", "fixed_after": "no"},
        ),
        row(4, "negative", "acknowledgment", choices=NONE),
        row(5, "negative", "substance"),
    ],
    "antigravity": [
        row(1, "positive", "fault_revealed", ["too_long", "too_dense"], REPLY_PARTIAL),
        row(2, "negative", "new_task", choices=NONE, confidence=2),
        row(3, "positive", "fault_revealed", ["wrong_device"], REPLY_PARTIAL, 1),
        row(4, "negative", "acknowledgment", choices=NONE),
        row(5, "negative", "substance"),
    ],
}

# Three units: two positives by majority with no leaf at two votes, and a unanimous negative.
QUEUED = {
    "claude": [
        row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED),
        row(2, "positive", "names_fault", ["point_last"], REPLY_FIXED),
        row(3, "negative", "new_task", choices=NONE),
    ],
    "codex": [
        row(1, "positive", "names_fault", ["hard_words"], REPLY_FIXED),
        row(2, "positive", "fault_revealed", ["said_twice"], REPLY_FIXED),
        row(3, "negative", "new_task", choices=NONE),
    ],
    "antigravity": [
        row(1, "positive", "fault_revealed", ["too_dense"], REPLY_FIXED),
        row(2, "negative", "new_task", choices=NONE),
        row(3, "negative", "new_task", choices=NONE),
    ],
}

# A panel of two, the even count the merge refuses before a family file is read: two units both families agree on.
TWO = {
    "red": [
        row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED),
        row(2, "negative", "acknowledgment", choices=NONE),
    ],
    "blue": [
        row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED),
        row(2, "negative", "acknowledgment", choices=NONE),
    ],
}

# A panel of five, four units: 3-2 positive on one leaf at three, 3-2 positive with a second leaf at one, 2-3 negative with no choice set at three, 4-1 positive with a leaf at three and another at two; orange writes its choice keys in the other order.
FIVE = {
    "red": [
        row(1, "positive", "names_fault", ["too_long", "too_dense"], REPLY_FIXED),
        row(2, "positive", "names_fault", ["said_twice"], REPLY_FIXED),
        row(3, "positive", "fault_revealed", ["wrong_device"], REPLY_PARTIAL),
        row(4, "positive", "rule_reask", ["in_pieces"], REPLY_PARTIAL),
    ],
    "orange": [
        row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED_REVERSED),
        row(
            2,
            "positive",
            "names_fault",
            ["said_twice", "point_last"],
            REPLY_FIXED_REVERSED,
        ),
        row(3, "positive", "fault_revealed", ["wrong_device"], REPLY_PARTIAL),
        row(4, "positive", "rule_reask", ["in_pieces"], REPLY_FIXED_REVERSED),
    ],
    "yellow": [
        row(1, "positive", "fault_revealed", ["too_long", "hard_words"], REPLY_FIXED),
        row(2, "positive", "names_fault", ["said_twice"], REPLY_FIXED),
        row(
            3,
            "negative",
            "artifact",
            choices={"object": "artifact", "fixed_after": "yes"},
        ),
        row(
            4, "positive", "rule_reask", ["in_pieces", "many_questions"], REPLY_PARTIAL
        ),
    ],
    "green": [
        row(1, "negative", "substance"),
        row(2, "negative", "new_task", choices=NONE),
        row(
            3,
            "negative",
            "artifact",
            choices={"object": "artifact", "fixed_after": "yes"},
        ),
        row(4, "positive", "names_fault", ["many_questions"], REPLY_PARTIAL),
    ],
    "blue": [
        row(1, "negative", "substance"),
        row(2, "negative", "new_task", choices=NONE),
        row(
            3,
            "negative",
            "artifact",
            choices={"object": "artifact", "fixed_after": "no"},
        ),
        row(4, "negative", "relay", choices=NONE),
    ],
}


def leaf_agreement(agreed: dict[str, int], positives: int) -> list[dict[str, Any]]:
    """The per-leaf block of agreement.json, every leaf of the vocabulary agreed on all `positives` unless `agreed` says fewer."""

    return [
        {
            "leaf": leaf,
            "agreed": agreed.get(leaf, positives),
            "rate": round(agreed.get(leaf, positives) / positives, 4),
        }
        for leaf in LEAVES
    ]


def adjudication_row(
    number: int, union: list[str], pick: list[str], reason: str = "names_fault"
) -> dict[str, Any]:
    """One adjudication row for unit `number`."""

    return {
        "session": SESSION,
        "uuid": uuid_of(number),
        "union": union,
        "pick": pick,
        "reason": reason,
    }


def votes_of(positives: int, negatives: int) -> tuple[FamilyRow, ...]:
    """A panel's rows for one unit: `positives` positive rows on one leaf, then `negatives` negative rows."""

    positive = row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED)
    negative = row(1, "negative", "substance")

    return tuple(
        FamilyRow.model_validate(template)
        for template in [positive] * positives + [negative] * negatives
    )


def refusal(argv: list[str]) -> str:
    """The one-line refusal main exits with under `argv`."""

    with pytest.raises(SystemExit) as caught:
        main(argv)

    return str(caught.value)


def test_a_settled_batch_merges_by_majority_with_the_agreement_and_the_record(
    tmp_path: Path,
) -> None:
    """The whole output of a batch no unit of which needs adjudication: the merged lines by majority, kappa 4/9 by hand (observed 11/15, chance 13/25), and every sha256 in the record."""

    batch = write_batch(tmp_path, 5)
    families = write_families(tmp_path, SETTLED)
    out = tmp_path / "out"

    main(
        [
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
        ]
    )

    assert read_lines(out / "units-x-merged.jsonl") == [
        {
            "session": SESSION,
            "uuid": uuid_of(1),
            "label": "positive",
            "leaves": ["too_long"],
            "choices": REPLY_FIXED,
        },
        {
            "session": SESSION,
            "uuid": uuid_of(2),
            "label": "positive",
            "leaves": ["said_twice"],
            "choices": REPLY_FIXED,
        },
        {"session": SESSION, "uuid": uuid_of(3), "label": "negative", "leaves": []},
        {
            "session": SESSION,
            "uuid": uuid_of(4),
            "label": "negative",
            "leaves": [],
            "choices": NONE,
        },
        {"session": SESSION, "uuid": uuid_of(5), "label": "negative", "leaves": []},
    ]
    assert read_lines(out / "adjudication-queue.jsonl") == []
    assert json.loads((out / "agreement.json").read_text()) == {
        "units": 5,
        "positives": 2,
        "unanimous": 3,
        "exact_rate": 0.6,
        "fleiss_kappa": 0.4444,
        "leaves": leaf_agreement(
            {"said_twice": 1, "too_dense": 1, "hard_words": 1, "restated_rule": 1}, 2
        ),
    }
    assert json.loads((out / "record.json").read_text()) == {
        "protocol": "2026-12-28",
        "vocabulary": {
            "source": "questions",
            "file": {"name": "set.yaml", "sha256": sha256_of(tmp_path / "set.yaml")},
        },
        "batch": {"name": "units-x.jsonl", "sha256": sha256_of(batch)},
        "families": {
            path.stem: {"name": path.name, "sha256": sha256_of(path)}
            for path in families
        },
        "adjudication": None,
        "outputs": {
            "queue": {
                "name": "adjudication-queue.jsonl",
                "sha256": sha256_of(out / "adjudication-queue.jsonl"),
            },
            "agreement": {
                "name": "agreement.json",
                "sha256": sha256_of(out / "agreement.json"),
            },
            "merged": {
                "name": "units-x-merged.jsonl",
                "sha256": sha256_of(out / "units-x-merged.jsonl"),
            },
        },
        "queued": 0,
        "counts": {
            "units": 5,
            "positives": 2,
            "negatives": 3,
            "adjudicated": 0,
            "leaves": {
                leaf: int(leaf in {"too_long", "said_twice"}) for leaf in LEAVES
            },
        },
    }
    refused = refusal(
        [
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
        ]
    )
    assert (
        refused
        == "merge: units-x-merged.jsonl: already written, frozen; remove it to merge again"
    )
    assert str(tmp_path) not in refused


def test_the_merge_under_a_loops_frozen_vocabulary_writes_the_bytes_the_set_gives(
    tmp_path: Path,
) -> None:
    """--vocabulary loop.json and --questions set.yaml over one batch write the merged file, the queue and the agreement byte for byte alike.

    The loop froze the set's vocabulary; record.json names the source each came under, the loop
    by its id, and is otherwise alike.
    """

    batch = write_batch(tmp_path, 5)
    families = write_families(tmp_path, SETTLED)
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
    rest = ["--batch", str(batch), "--families", *map(str, families), "--out"]

    main([*questions(tmp_path), *rest, str(tmp_path / "by-set")])
    main(["--vocabulary", str(folder / "loop.json"), *rest, str(tmp_path / "by-loop")])

    for name in ("units-x-merged.jsonl", "adjudication-queue.jsonl", "agreement.json"):
        assert (tmp_path / "by-loop" / name).read_bytes() == (
            tmp_path / "by-set" / name
        ).read_bytes(), name
    records = {
        out: json.loads((tmp_path / out / "record.json").read_text(encoding="utf-8"))
        for out in ("by-set", "by-loop")
    }
    assert records["by-loop"].pop("vocabulary") == {
        "source": "vocabulary",
        "file": {"name": "loop.json", "sha256": loop.id},
    }
    assert records["by-set"].pop("vocabulary")["source"] == "questions"
    assert records["by-loop"] == records["by-set"]


def test_the_merge_takes_exactly_one_of_questions_and_vocabulary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither flag and both flags are usage errors, exit 2, naming the two flags and no path, before an input is read."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    flags = questions(tmp_path)
    out = tmp_path / "o"
    rest = ["--batch", str(batch), "--families", *map(str, families), "--out", str(out)]

    with pytest.raises(SystemExit) as neither:
        main(rest)
    missing = capsys.readouterr().err
    with pytest.raises(SystemExit) as both:
        main([*flags, "--vocabulary", flags[1], *rest])
    doubled = capsys.readouterr().err

    assert neither.value.code == 2
    assert "one of the arguments --questions --vocabulary is required" in missing
    assert both.value.code == 2
    assert "argument --vocabulary: not allowed with argument --questions" in doubled
    assert str(tmp_path) not in missing + doubled
    assert not out.exists()


def test_the_merge_follows_the_vocabularys_leaves_and_overall(tmp_path: Path) -> None:
    """Under a set with an eleventh leaf whose overall is the subject question's reply_text class, the merge follows both.

    A positive on the eleventh leaf merges, the agreement lists eleven leaves with it last, and a
    positive whose object is the reply is refused by row, the vocabulary's overall being another
    question.
    """

    questions_file = tmp_path / "other.yaml"
    write_question_set(
        questions_file, leaves=(*LEAVES, "eleventh"), overall=("subject", "reply_text")
    )
    batch = write_batch(tmp_path, 2)
    positive = {"subject": "reply_text"}
    rows = [
        row(1, "positive", "names_fault", ["eleventh"], positive),
        row(2, "negative", "substance", choices={"subject": "none"}),
    ]
    families = write_families(tmp_path, {"red": rows, "green": rows, "blue": rows})
    out = tmp_path / "out"
    shared = ["--questions", str(questions_file), "--batch", str(batch), "--families"]

    main([*shared, *map(str, families), "--out", str(out)])

    assert read_lines(out / "units-x-merged.jsonl")[0] == {
        "session": SESSION,
        "uuid": uuid_of(1),
        "label": "positive",
        "leaves": ["eleventh"],
        "choices": positive,
    }
    agreement = json.loads((out / "agreement.json").read_text(encoding="utf-8"))
    assert [entry["leaf"] for entry in agreement["leaves"]] == [*LEAVES, "eleventh"]
    (tmp_path / "object").mkdir()
    by_object = write_families(
        tmp_path / "object",
        {
            "red": [
                row(1, "positive", "names_fault", ["eleventh"], REPLY_FIXED),
                rows[1],
            ],
            "green": rows,
            "blue": rows,
        },
    )
    refused = refusal([*shared, *map(str, by_object), "--out", str(tmp_path / "o2")])
    assert refused == (
        "merge: red.jsonl:1: choices: a positive unit's overall question is at the class "
        "that means pushback, a negative unit's is not"
    )


def test_the_merge_refuses_an_unreadable_vocabulary_source_by_the_given_name_and_the_kind(
    tmp_path: Path,
) -> None:
    """A vocabulary source the system refuses is said by the argument's name as given and the errno's kind, no path, no traceback, nothing written; denials the kernel keeps for root too.

    Under --vocabulary the loop's pinned baseline set carries a name over the system's length,
    and the merge ends on one line with the set's role; under --questions the set's own read,
    the reader the merge calls, finds no descriptor left and says the name as given.
    """

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    folder = tmp_path / "loop"
    folder.mkdir()
    round0 = folder / "round0.json"
    round0.write_text("{}\n", encoding="utf-8")
    loop = loop_stub(
        truths_of(48), folder=folder, resamples=RESAMPLES, seed=SEED
    ).model_copy(update={"round0": pinned(round0)})
    unsearchable = Path(loop.baseline.path).with_name("b" * 300 + ".yaml")
    loop = with_identity(
        loop.model_copy(
            update={
                "baseline": loop.baseline.model_copy(update={"path": str(unsearchable)})
            }
        )
    )
    write_record(folder / "loop.json", loop)
    unreadable = tmp_path / "unreadable.yaml"
    write_question_set(unreadable)
    rest = ["--batch", str(batch), "--families", *map(str, families), "--out"]

    by_loop = refusal(
        ["--vocabulary", str(folder / "loop.json"), *rest, str(tmp_path / "o1")]
    )
    with pytest.raises(ValueError) as by_set, no_descriptor_left():
        read_vocabulary(unreadable, None)

    assert by_loop == "merge: loop.json: the baseline question set: File name too long"
    assert str(by_set.value) == "unreadable.yaml: Too many open files"
    assert str(tmp_path) not in by_loop + str(by_set.value)
    assert not (tmp_path / "o1").exists()


def test_the_merges_parser_refuses_a_vocabulary_source_the_system_will_not_let_it_look_at_by_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the system refuses the existence check of --questions or --vocabulary, the parser refuses the flag by the name as given and the errno's kind, exit 2, never by the error's own path or words, which a library may fill with one."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    stored = tmp_path / "stored-baseline.yaml"
    write_question_set(stored)
    links = {}
    for flag, name in ((QUESTIONS, "given-baseline.yaml"), (LOOP, "given-loop.json")):
        links[flag] = tmp_path / name
        links[flag].symlink_to(stored)
    rest = ["--batch", str(batch), "--families", *map(str, families), "--out"]

    stat = Path.stat

    def denied(path: Path, **kwargs: bool) -> object:
        if path in links.values():
            raise PermissionError(13, "planted words", "planted path")
        return stat(path, **kwargs)

    errors = {}
    for flag, link in links.items():
        monkeypatch.setattr(Path, "stat", denied)
        with pytest.raises(SystemExit) as caught:
            main([f"--{flag}", str(link), *rest, str(tmp_path / "out")])
        monkeypatch.undo()
        assert caught.value.code == 2
        errors[flag] = capsys.readouterr().err

    assert (
        f"argument --{QUESTIONS}: given-baseline.yaml: Permission denied"
        in errors[QUESTIONS]
    )
    assert f"argument --{LOOP}: given-loop.json: Permission denied" in errors[LOOP]
    for error in errors.values():
        assert "planted" not in error and "stored" not in error
        assert str(tmp_path) not in error and "Traceback" not in error
    assert not (tmp_path / "out").exists()


def test_fleiss_kappa_on_a_hand_table() -> None:
    """Fleiss' kappa by hand on four units rated (3,0), (2,1), (0,3), (1,2): observed 2/3, chance 1/2, kappa 1/3; one category throughout is undefined, never 1 or 0."""

    assert fleiss_kappa([(3, 0), (2, 1), (0, 3), (1, 2)]) == pytest.approx(1 / 3)
    assert fleiss_kappa([(3, 0), (3, 0)]) is None


def test_a_queued_unit_waits_for_the_adjudication_and_takes_its_pick(
    tmp_path: Path,
) -> None:
    """A positive by majority with no leaf at two votes gets no merged file from merge, a queue row with the union, and its pick from apply-adjudication."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    out = tmp_path / "out"
    shared = [
        *questions(tmp_path),
        "--batch",
        str(batch),
        "--families",
        *map(str, families),
        "--out",
        str(out),
    ]

    main(shared)

    assert not (out / "units-x-merged.jsonl").exists()
    queue = [
        {
            "session": SESSION,
            "uuid": uuid_of(1),
            "union": ["too_long", "too_dense", "hard_words"],
        },
        {"session": SESSION, "uuid": uuid_of(2), "union": ["said_twice", "point_last"]},
    ]
    assert read_lines(out / "adjudication-queue.jsonl") == queue
    record = json.loads((out / "record.json").read_text())
    assert (record["queued"], record["counts"], sorted(record["outputs"])) == (
        2,
        None,
        ["agreement", "queue"],
    )

    adjudication = tmp_path / "adjudication.jsonl"
    write_lines(
        adjudication,
        [
            adjudication_row(1, queue[0]["union"], ["hard_words"]),
            adjudication_row(
                2, queue[1]["union"], ["point_last", "said_twice"], "fault_revealed"
            ),
        ],
    )
    main(["apply-adjudication", *shared, "--adjudication", str(adjudication)])

    assert read_lines(out / "units-x-merged.jsonl") == [
        {
            "session": SESSION,
            "uuid": uuid_of(1),
            "label": "positive",
            "leaves": ["hard_words"],
            "choices": REPLY_FIXED,
        },
        {
            "session": SESSION,
            "uuid": uuid_of(2),
            "label": "positive",
            "leaves": ["said_twice", "point_last"],
            "choices": REPLY_FIXED,
        },
        {
            "session": SESSION,
            "uuid": uuid_of(3),
            "label": "negative",
            "leaves": [],
            "choices": NONE,
        },
    ]
    record = json.loads((out / "record.json").read_text())
    assert record["adjudication"] == {
        "name": "adjudication.jsonl",
        "sha256": sha256_of(adjudication),
    }
    assert record["queued"] == 0
    assert record["counts"] == {
        "units": 3,
        "positives": 2,
        "negatives": 1,
        "adjudicated": 2,
        "leaves": {
            leaf: int(leaf in {"said_twice", "point_last", "hard_words"})
            for leaf in LEAVES
        },
    }


def test_merge_refuses_an_even_panel_by_its_count_before_reading_a_family_file(
    tmp_path: Path,
) -> None:
    """Two or four family files are refused naming the flag, the count and why, so a tie on the label never reaches the merge; nothing is written."""

    batch_two = write_batch(tmp_path, 2, "units-two.jsonl")
    two = write_families(tmp_path, TWO)
    batch_four = write_batch(tmp_path, 5)
    four = write_families(tmp_path, {**SETTLED, "fourth": SETTLED["antigravity"]})
    out = tmp_path / "out"
    why = "a panel is odd (an even panel could tie, and a tie could only be settled positive)"

    assert (
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(batch_two),
                "--families",
                *map(str, two),
                "--out",
                str(out),
            ]
        )
        == f"merge: --families: 2 given, {why}"
    )
    assert (
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(batch_four),
                "--families",
                *map(str, four),
                "--out",
                str(out),
            ]
        )
        == f"merge: --families: 4 given, {why}"
    )
    assert not out.exists()


def test_a_five_family_panel_settles_by_three_of_five(tmp_path: Path) -> None:
    """Over five families the label, a leaf and a choice set take three votes: a leaf at two is dropped, a 2-3 unit is negative, a 4-1 unit keeps the leaf three gave; kappa -7/48 by hand (observed 0.45, chance 0.52)."""

    batch = write_batch(tmp_path, 4)
    families = write_families(tmp_path, FIVE)
    out = tmp_path / "out"

    main(
        [
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
        ]
    )

    assert read_lines(out / "units-x-merged.jsonl") == [
        {
            "session": SESSION,
            "uuid": uuid_of(1),
            "label": "positive",
            "leaves": ["too_long"],
            "choices": REPLY_FIXED,
        },
        {
            "session": SESSION,
            "uuid": uuid_of(2),
            "label": "positive",
            "leaves": ["said_twice"],
            "choices": REPLY_FIXED,
        },
        {"session": SESSION, "uuid": uuid_of(3), "label": "negative", "leaves": []},
        {
            "session": SESSION,
            "uuid": uuid_of(4),
            "label": "positive",
            "leaves": ["in_pieces"],
            "choices": REPLY_PARTIAL,
        },
    ]
    assert read_lines(out / "adjudication-queue.jsonl") == []
    assert json.loads((out / "agreement.json").read_text()) == {
        "units": 4,
        "positives": 3,
        "unanimous": 0,
        "exact_rate": 0.0,
        "fleiss_kappa": -0.1458,
        "leaves": leaf_agreement(
            {
                "too_long": 2,
                "said_twice": 2,
                "too_dense": 2,
                "in_pieces": 2,
                "point_last": 2,
                "hard_words": 2,
                "many_questions": 2,
            },
            3,
        ),
    }
    record = json.loads((out / "record.json").read_text())
    assert (list(record["families"]), record["queued"], record["counts"]) == (
        ["red", "orange", "yellow", "green", "blue"],
        0,
        {
            "units": 4,
            "positives": 3,
            "negatives": 1,
            "adjudicated": 0,
            "leaves": {
                leaf: int(leaf in {"too_long", "said_twice", "in_pieces"})
                for leaf in LEAVES
            },
        },
    )


def test_every_order_of_the_family_files_writes_the_same_bytes_but_the_record_list(
    tmp_path: Path,
) -> None:
    """Under every permutation of the three pinned families, and of the five with orange's choice keys in the other order, the merged, queue and agreement bytes are one, and record.json differs in its families list alone, which follows the order given."""

    for rows, count in ((SETTLED, 5), (FIVE, 4)):
        batch = write_batch(tmp_path, count, f"units-{len(rows)}.jsonl")
        families = write_families(tmp_path, rows)
        outputs = (
            f"{batch.stem}-merged.jsonl",
            "adjudication-queue.jsonl",
            "agreement.json",
        )
        hashes = set()
        entries = set()
        rest = []
        for number, order in enumerate(permutations(families)):
            out = tmp_path / f"out-{len(rows)}-{number}"
            main(
                [
                    *questions(tmp_path),
                    "--batch",
                    str(batch),
                    "--families",
                    *map(str, order),
                    "--out",
                    str(out),
                ]
            )
            hashes.add(tuple(sha256_of(out / name) for name in outputs))
            record = json.loads((out / "record.json").read_text())
            assert list(record["families"]) == [path.stem for path in order]
            entries.add(json.dumps(record["families"], sort_keys=True))
            rest.append(
                {key: value for key, value in record.items() if key != "families"}
            )

        assert len(hashes) == 1, len(rows)
        assert len(entries) == 1, len(rows)
        assert all(record == rest[0] for record in rest), len(rows)


def test_merge_refuses_an_id_off_the_shape_at_the_row_and_never_echoes_it(
    tmp_path: Path,
) -> None:
    """A sentence in the uuid of a batch row listed twice, in a family row's session, or in an adjudication row's uuid is refused by place and kind at its row, the sentence absent from the line, since a refusal names the kind and never the value."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    sentence_batch = tmp_path / "units-s.jsonl"
    write_lines(
        sentence_batch,
        [{"session": SESSION, "uuid": SENTENCE, "label": "", "leaves": []}] * 2,
    )
    (tmp_path / "family").mkdir()
    sentence_family = write_families(
        tmp_path / "family",
        {
            **QUEUED,
            "codex": [
                {**QUEUED["codex"][0], "session": SENTENCE},
                *QUEUED["codex"][1:],
            ],
        },
    )
    adjudication = tmp_path / "adjudication.jsonl"
    write_lines(
        adjudication,
        [
            {**adjudication_row(1, UNION_1, ["hard_words"]), "uuid": SENTENCE},
            adjudication_row(2, UNION_2, ["point_last"]),
        ],
    )
    out = tmp_path / "out"
    kind = "is no uuid in its lowercase text form"

    refused = [
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(sentence_batch),
                "--families",
                *map(str, families),
                "--out",
                str(out),
            ]
        ),
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                *map(str, sentence_family),
                "--out",
                str(out),
            ]
        ),
        refusal(
            [
                "apply-adjudication",
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                *map(str, families),
                "--out",
                str(out),
                "--adjudication",
                str(adjudication),
            ]
        ),
    ]

    assert refused == [
        f"merge: units-s.jsonl:1: uuid: {kind}",
        f"merge: codex.jsonl:1: session: {kind}",
        f"merge: adjudication.jsonl:1: uuid: {kind}",
    ]
    assert not any(SENTENCE in line or str(tmp_path) in line for line in refused)
    assert not (out / "units-x-merged.jsonl").exists()


def test_merge_refuses_a_key_the_file_wrote_by_its_position_and_never_echoes_it(
    tmp_path: Path,
) -> None:
    """A sentence as an extra key of a family row, as a choices key with a boolean value, or as an extra key of an adjudication row is refused by the key's position among the row's keys, the sentence absent from the line."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    out = tmp_path / "out"
    first, *rest = QUEUED["codex"]
    (tmp_path / "extra").mkdir()
    extra = write_families(
        tmp_path / "extra", {**QUEUED, "codex": [{**first, SENTENCE: "x"}, *rest]}
    )
    (tmp_path / "typed").mkdir()
    typed = write_families(
        tmp_path / "typed",
        {
            **QUEUED,
            "codex": [{**first, "choices": {"object": "reply", SENTENCE: True}}, *rest],
        },
    )
    adjudication = tmp_path / "adjudication.jsonl"
    write_lines(
        adjudication,
        [
            {**adjudication_row(1, UNION_1, ["hard_words"]), SENTENCE: "x"},
            adjudication_row(2, UNION_2, ["point_last"]),
        ],
    )
    shared = [*questions(tmp_path), "--batch", str(batch), "--out", str(out)]

    refused = [
        refusal([*shared, "--families", *map(str, extra)]),
        refusal([*shared, "--families", *map(str, typed)]),
        refusal(
            [
                "apply-adjudication",
                *shared,
                "--families",
                *map(str, families),
                "--adjudication",
                str(adjudication),
            ]
        ),
    ]

    assert refused == [
        f"merge: codex.jsonl:1: {place_among(first, SENTENCE)}: Extra inputs are not permitted",
        "merge: codex.jsonl:1: choices key 2 of 2, [key]: String should match pattern '^[A-Za-z][A-Za-z0-9_-]*$'",
        f"merge: adjudication.jsonl:1: {place_among(adjudication_row(1, UNION_1, ['hard_words']), SENTENCE)}: Extra inputs are not permitted",
    ]
    assert not any(SENTENCE in line or str(tmp_path) in line for line in refused)
    assert not out.exists()


@pytest.mark.parametrize(
    ("case", "content", "fault"),
    [
        (
            "a brace alone",
            b"{\n",
            ":1: not JSON at character 1",
        ),
        (
            "a byte outside UTF-8",
            b"\xff\n",
            ": not UTF-8: invalid start byte at byte 0",
        ),
        ("an empty object", b"{}\n", ":1: session: Field required"),
        (
            "an id of 4301 digits",
            b'{"session": ' + b"1" * 4301 + b"}\n",
            ":1: an integer past 4300 digits",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and " " in value else None,
)
@pytest.mark.parametrize("name", ["units-x.jsonl", "codex.jsonl", "adjudication.jsonl"])
def test_merge_refuses_a_malformed_input_as_one_line_before_writing(
    tmp_path: Path, name: str, case: str, content: bytes, fault: str
) -> None:
    """A batch, family or adjudication file holding a brace alone, a byte outside UTF-8, an empty object, or an id past the parser's integer limit is refused as one line by the file's name, the line and the kind, nothing written under --out."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    adjudication = tmp_path / "adjudication.jsonl"
    write_lines(
        adjudication,
        [
            adjudication_row(1, UNION_1, ["hard_words"]),
            adjudication_row(2, UNION_2, ["point_last"]),
        ],
    )
    (tmp_path / name).write_bytes(content)
    out = tmp_path / "out"
    argv = [
        *questions(tmp_path),
        "--batch",
        str(batch),
        "--families",
        *map(str, families),
        "--out",
        str(out),
    ]
    if name == "adjudication.jsonl":
        argv = ["apply-adjudication", *argv, "--adjudication", str(adjudication)]

    refused = refusal(argv)

    assert refused == f"merge: {name}{fault}", case
    assert str(tmp_path) not in refused
    assert not out.exists()


def test_crlf_inputs_merge_to_the_bytes_their_lf_twins_merge_to(tmp_path: Path) -> None:
    """A batch and family files with CRLF line ends merge to the merged, queue and agreement bytes their LF twins give, since the kit reads text as Python's text mode decodes it; record.json's input hashes, of the bytes, differ."""

    outputs = {}
    for ending in ("lf", "crlf"):
        folder = tmp_path / ending
        folder.mkdir()
        batch = write_batch(folder, 5)
        families = write_families(folder, SETTLED)
        if ending == "crlf":
            for path in (batch, *families):
                path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        out = folder / "out"
        main(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                *map(str, families),
                "--out",
                str(out),
            ]
        )
        names = ("units-x-merged.jsonl", "adjudication-queue.jsonl", "agreement.json")
        record = json.loads((out / "record.json").read_text())
        outputs[ending] = (
            [sha256_of(out / name) for name in names],
            record["batch"]["sha256"],
        )

    assert outputs["crlf"][0] == outputs["lf"][0]
    assert outputs["crlf"][1] != outputs["lf"][1]


def test_each_input_is_read_once_and_never_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch, each family file and the adjudication file are read once each, as bytes, so record.json's hashes are of the bytes read; Path.read_text is never called.

    The count is at the one open the shared regular-file read makes.
    """

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    adjudication = tmp_path / "adjudication.jsonl"
    write_lines(
        adjudication,
        [
            adjudication_row(1, UNION_1, ["hard_words"]),
            adjudication_row(2, UNION_2, ["point_last"]),
        ],
    )
    reads: Counter[str] = Counter()
    opened = os.open

    def counted(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        reads[Path(os.fsdecode(path)).name] += 1
        return opened(path, flags, mode, dir_fd=dir_fd)

    def never(self: Path, *_: object, **__: object) -> str:
        raise AssertionError(f"read_text on {self.name}")

    monkeypatch.setattr(os, "open", counted)
    monkeypatch.setattr(Path, "read_text", never)

    main(
        [
            "apply-adjudication",
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(tmp_path / "out"),
            "--adjudication",
            str(adjudication),
        ]
    )

    assert reads == {
        "set.yaml": 1,
        "units-x.jsonl": 1,
        "claude.jsonl": 1,
        "codex.jsonl": 1,
        "antigravity.jsonl": 1,
        "adjudication.jsonl": 1,
    }


@pytest.mark.parametrize(
    "separator", ["\u2028", "\u2029", "\x85"], ids=["U+2028", "U+2029", "U+0085"]
)
def test_a_row_holding_a_line_or_paragraph_separator_in_a_string_is_one_row(
    tmp_path: Path, separator: str
) -> None:
    """A batch row with the character in an ignored field is one row, since rows end at the newline alone, and the family rows beside it read whole.

    A family row's own strings are ids, classes and leaves, which carry no such character; the
    merged unit carries the value as written.
    """

    marked = {"object": "reply", "fixed_after": "yes"}
    batch = tmp_path / "units-x.jsonl"
    batch.write_text(
        "".join(
            json.dumps(
                {
                    "session": SESSION,
                    "uuid": uuid_of(number),
                    "label": "",
                    "leaves": [],
                    "note": f"a{separator}b",
                },
                ensure_ascii=False,
            )
            + "\n"
            for number in range(1, 6)
        ),
        encoding="utf-8",
        newline="",
    )
    rows = {
        family: [
            row(1, "positive", "names_fault", ["too_long"], marked),
            *SETTLED[family][1:],
        ]
        for family in SETTLED
    }
    families = []
    for family, lines in rows.items():
        path = tmp_path / f"{family}.jsonl"
        path.write_text(
            "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
            encoding="utf-8",
            newline="",
        )
        families.append(path)
    out = tmp_path / "out"

    main(
        [
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
        ]
    )

    merged = read_lines(out / "units-x-merged.jsonl")
    assert merged[0]["choices"] == marked
    assert len(merged) == 5


def test_merge_refuses_an_out_that_is_a_file_at_the_flag_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An --out that is a regular file is refused at the flag by the house guard, exit 2, the flag and fixed words alone, the file untouched and nothing written beside it; the run once reached the folder's making and refused by the file's name."""

    batch = write_batch(tmp_path, 5)
    families = write_families(tmp_path, SETTLED)
    flags = questions(tmp_path)
    out = tmp_path / "out.txt"
    out.write_text("keep", encoding="utf-8")
    before = sorted(path.name for path in tmp_path.iterdir())

    with pytest.raises(SystemExit) as caught:
        main(
            [
                *flags,
                "--batch",
                str(batch),
                "--families",
                *map(str, families),
                "--out",
                str(out),
            ]
        )

    error = capsys.readouterr().err
    assert caught.value.code == 2
    assert error.splitlines()[-1].endswith("argument --out: a file, not a folder")
    assert str(tmp_path) not in error
    assert out.read_text(encoding="utf-8") == "keep"
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_merge_refuses_a_folder_at_the_queues_path_by_its_name_and_writes_nothing(
    tmp_path: Path,
) -> None:
    """A folder already at --out/adjudication-queue.jsonl makes the first write fail; the refusal is one line naming the file alone with the system's words, exit 1, and no file is written under --out."""

    batch = write_batch(tmp_path, 5)
    families = write_families(tmp_path, SETTLED)
    out = tmp_path / "out"
    (out / "adjudication-queue.jsonl").mkdir(parents=True)

    refused = refusal(
        [
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
        ]
    )

    assert refused == "merge: adjudication-queue.jsonl: Is a directory"
    assert str(tmp_path) not in refused
    assert not any(path.is_file() for path in out.rglob("*"))


def test_merge_refuses_an_unknown_flag_by_its_count_never_echoing_the_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--adjudication given without the apply-adjudication word is an unknown flag; argparse refuses it, exit 2, as a count of tokens not shown, the path absent from stderr; nothing is written."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    out = tmp_path / "out"
    stray = ["--adjudication", str(tmp_path / "deep" / "adjudication.jsonl")]

    with pytest.raises(SystemExit) as caught:
        main(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                *map(str, families),
                "--out",
                str(out),
                *stray,
            ]
        )

    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "unrecognized arguments: 2 token(s) not shown" in error
    assert str(tmp_path) not in error
    assert not out.exists()


@pytest.mark.parametrize(("size", "needed"), [(3, 2), (5, 3), (7, 4)])
def test_a_majority_is_more_than_half_of_the_odd_panel(size: int, needed: int) -> None:
    """Over an odd panel of 3, 5 or 7 the majority is 2, 3 or 4: that many positives make the label positive, one fewer makes it negative."""

    assert majority_of(size) == needed
    assert majority_label(votes_of(needed, size - needed)) == "positive"
    assert majority_label(votes_of(needed - 1, size - needed + 1)) == "negative"


@pytest.mark.parametrize(
    ("case", "edit", "message"),
    [
        (
            "a unit of the batch with no row",
            lambda rows: rows[:4],
            f"codex.jsonl: unit {SESSION} {uuid_of(5)} has no row, 1 of 5 missing",
        ),
        (
            "a row outside the batch",
            lambda rows: [*rows, row(6, "negative", "substance")],
            f"codex.jsonl:6: unit {SESSION} {uuid_of(6)} is outside the batch",
        ),
        (
            "a unit listed twice",
            lambda rows: [*rows, rows[0]],
            f"codex.jsonl:6: unit {SESSION} {uuid_of(1)} is listed twice",
        ),
        (
            "a positive with no leaf",
            lambda rows: [
                row(1, "positive", "names_fault", [], REPLY_FIXED),
                *rows[1:],
            ],
            "codex.jsonl:1: a positive unit names at least one leaf, a negative none",
        ),
        (
            "a leaf outside the vocabulary",
            lambda rows: [
                row(1, "positive", "names_fault", ["too_loud"], REPLY_FIXED),
                *rows[1:],
            ],
            "codex.jsonl:1: leaves.0: names a leaf outside the vocabulary",
        ),
        (
            "a negative's reason on a positive",
            lambda rows: [
                row(1, "positive", "new_task", ["too_long"], REPLY_FIXED),
                *rows[1:],
            ],
            "codex.jsonl:1: reason: is no reason for the label given",
        ),
        (
            "a confidence off the scale",
            lambda rows: [
                row(1, "positive", "names_fault", ["too_long"], REPLY_FIXED, 4),
                *rows[1:],
            ],
            "codex.jsonl:1: confidence: Input should be less than or equal to 3",
        ),
        (
            "a positive whose object is not the reply",
            lambda rows: [
                row(1, "positive", "names_fault", ["too_long"], NONE),
                *rows[1:],
            ],
            "codex.jsonl:1: choices: a positive unit's overall question is at the class that means pushback, a negative unit's is not",
        ),
        (
            "a key outside the row shape",
            lambda rows: [{**rows[0], "note": "x"}, *rows[1:]],
            f"codex.jsonl:1: {place_among(SETTLED['codex'][0], 'note')}: Extra inputs are not permitted",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and " " in value else None,
)
def test_merge_refuses_a_family_file_off_the_batch_or_off_the_shape_naming_the_row(
    tmp_path: Path, case: str, edit: Edit, message: str
) -> None:
    """A family file is refused by its name alone and the row, before anything is written: a missing, extra or repeated unit, a positive without a leaf, a leaf or a reason or a key outside the closed lists."""

    batch = write_batch(tmp_path, 5)
    families = write_families(tmp_path, {**SETTLED, "codex": edit(SETTLED["codex"])})
    out = tmp_path / "out"

    refused = refusal(
        [
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
        ]
    )

    assert refused.startswith(f"merge: {message}"), case
    assert str(tmp_path) not in refused, case
    assert not out.exists()


def test_merge_refuses_a_family_set_or_a_batch_off_the_protocol(tmp_path: Path) -> None:
    """The family files are a panel, two or more distinct family names by stem, and the batch lists some unit once: a stem outside the name rule, a family twice, one file alone, an empty batch, and a unit listed twice are refused by file name."""

    batch = write_batch(tmp_path, 5)
    claude, codex, antigravity = map(str, write_families(tmp_path, SETTLED))
    (tmp_path / "two-b.jsonl").write_bytes(
        (tmp_path / "antigravity.jsonl").read_bytes()
    )
    (tmp_path / "empty.jsonl").write_text("\n")
    write_lines(
        tmp_path / "twice.jsonl", [{"session": SESSION, "uuid": uuid_of(1)}] * 2
    )
    out = tmp_path / "out"
    two_b = str(tmp_path / "two-b.jsonl")
    empty = str(tmp_path / "empty.jsonl")
    twice = str(tmp_path / "twice.jsonl")

    refused = [
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                claude,
                codex,
                two_b,
                "--out",
                str(out),
            ]
        ),
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                claude,
                codex,
                claude,
                "--out",
                str(out),
            ]
        ),
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                claude,
                "--out",
                str(out),
            ]
        ),
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                empty,
                "--families",
                claude,
                codex,
                antigravity,
                "--out",
                str(out),
            ]
        ),
        refusal(
            [
                *questions(tmp_path),
                "--batch",
                twice,
                "--families",
                claude,
                codex,
                antigravity,
                "--out",
                str(out),
            ]
        ),
    ]

    assert refused == [
        "merge: two-b.jsonl: the stem is no family name: ASCII letters, digits and underscores, no digit first, at most 32 characters",
        "merge: claude.jsonl: the family claude is given twice",
        "merge: --families: 1 given, a panel is 2 or more families",
        "merge: empty.jsonl: no unit listed",
        f"merge: twice.jsonl:2: unit {SESSION} {uuid_of(1)} is listed twice",
    ]
    assert not any(str(tmp_path) in line for line in refused)
    assert not out.exists()


def test_merge_refuses_a_missing_input_by_its_name_exiting_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A --families or --batch path with no file behind it is refused by argparse, exit 2, naming the file by its name alone, never its folder."""

    batch = write_batch(tmp_path, 5)
    claude, codex, _ = map(str, write_families(tmp_path, SETTLED))
    missing = str(tmp_path / "missing.jsonl")

    with pytest.raises(SystemExit) as caught:
        main(
            [
                *questions(tmp_path),
                "--batch",
                str(batch),
                "--families",
                claude,
                codex,
                missing,
                "--out",
                str(tmp_path / "out"),
            ]
        )

    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "argument --families: missing.jsonl: no such file" in error
    assert str(tmp_path) not in error
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("case", "rows", "message"),
    [
        (
            "a pick outside the union",
            [
                adjudication_row(1, UNION_1, ["said_twice"]),
                adjudication_row(2, UNION_2, ["point_last"]),
            ],
            "adjudication.jsonl:1: pick.0: names a leaf outside the union",
        ),
        (
            "an empty pick",
            [
                adjudication_row(1, UNION_1, []),
                adjudication_row(2, UNION_2, ["point_last"]),
            ],
            "adjudication.jsonl:1: pick: List should have at least 1 item",
        ),
        (
            "a pick repeating a leaf",
            [
                adjudication_row(1, UNION_1, ["too_long", "too_long"]),
                adjudication_row(2, UNION_2, ["point_last"]),
            ],
            "adjudication.jsonl:1: pick.1: names a leaf again",
        ),
        (
            "a pick made from another union",
            [
                adjudication_row(1, ["too_long"], ["too_long"]),
                adjudication_row(2, UNION_2, ["point_last"]),
            ],
            f"adjudication.jsonl:1: unit {SESSION} {uuid_of(1)} was adjudicated from another union",
        ),
        (
            "a unit not in the queue",
            [
                adjudication_row(1, UNION_1, ["too_long"]),
                adjudication_row(2, UNION_2, ["point_last"]),
                adjudication_row(3, ["too_long"], ["too_long"]),
            ],
            f"adjudication.jsonl:3: unit {SESSION} {uuid_of(3)} is not in the queue",
        ),
        (
            "a unit adjudicated twice",
            [
                adjudication_row(1, UNION_1, ["too_long"]),
                adjudication_row(2, UNION_2, ["point_last"]),
                adjudication_row(1, UNION_1, ["too_dense"]),
            ],
            f"adjudication.jsonl:3: unit {SESSION} {uuid_of(1)} is adjudicated twice",
        ),
        (
            "a queued unit with no adjudication",
            [adjudication_row(1, UNION_1, ["too_long"])],
            f"adjudication.jsonl: unit {SESSION} {uuid_of(2)} has no adjudication, 1 of 2 missing",
        ),
        (
            "a negative's reason on a pick",
            [
                adjudication_row(1, UNION_1, ["too_long"], "new_task"),
                adjudication_row(2, UNION_2, ["point_last"]),
            ],
            "adjudication.jsonl:1: reason: Input should be",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and " " in value else None,
)
def test_apply_adjudication_refuses_a_pick_off_the_queue_naming_the_row(
    tmp_path: Path,
    case: str,
    rows: list[dict[str, Any]],
    message: str,
) -> None:
    """The adjudication file is refused by its name alone and the row when a pick leaves the union or is empty or repeats, was made from another union, names a unit off the queue, comes twice, or is missing for a queued unit; no merged file results."""

    batch = write_batch(tmp_path, 3)
    families = write_families(tmp_path, QUEUED)
    adjudication = tmp_path / "adjudication.jsonl"
    write_lines(adjudication, rows)
    out = tmp_path / "out"

    refused = refusal(
        [
            "apply-adjudication",
            *questions(tmp_path),
            "--batch",
            str(batch),
            "--families",
            *map(str, families),
            "--out",
            str(out),
            "--adjudication",
            str(adjudication),
        ]
    )

    assert refused.startswith(f"merge: {message}"), case
    assert str(tmp_path) not in refused, case
    assert not (out / "units-x-merged.jsonl").exists()


def test_an_empty_out_is_refused_at_the_flag_before_anything_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--out ""` is refused at the flag as no folder, exit 2, value-free, under both forms, and nothing lands in the working directory: a bare Path once resolved it to the working directory and the four files were written there."""

    batch = tmp_path / "batch.jsonl"
    batch.write_text("", encoding="utf-8")
    families = [tmp_path / f"{name}.jsonl" for name in ("red", "green", "blue")]
    for family in families:
        family.write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    shared = ["--batch", str(batch), "--families", *map(str, families), "--out", ""]

    for argv in (shared, ["apply-adjudication", *shared, "--adjudication", str(batch)]):
        with pytest.raises(SystemExit) as caught:
            main(argv)

        assert caught.value.code == 2
        assert (
            capsys.readouterr()
            .err.splitlines()[-1]
            .endswith("argument --out: an empty name is no folder")
        )

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "batch.jsonl",
        "blue.jsonl",
        "green.jsonl",
        "red.jsonl",
    ]

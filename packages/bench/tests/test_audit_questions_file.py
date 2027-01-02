"""The audit's question set as data: `audit run --questions FILE` asks in the file's words and shape, under the sha256 of its bytes, and the tests' set is a hand-written file of that shape.

The controls: a byte-for-byte copy of the tests' set reads as the same set under the same
sha256, a candidate file asks in its own words, and the requests, records and run record follow
the file alone. The refusals, each with a passing twin: a section without its overall, an overall
or a leaf naming no question or one of the wrong shape, a block question missing or misshapen, a
blank text, a per-block text with no place for the number, a file outside the contract, a stray
key by its place among the keys, a text slipped into a name's place by that place, a file the
strict loader refuses, a key given twice, a merge key, a key that is no plain string, a tagged
scalar or a surrogate code point, each at its line and column, PyYAML's own errors by kind at
their mark, a file that is no .yaml file, never echoing a text. A resume under another file is
refused both ways.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import (
    DATA,
    LOGS,
    ONE,
    QUESTIONS,
    QUESTIONS_FILE,
    StillClock,
    a_unit,
    exit_and_stderr,
    options,
    question_document,
    question_file,
    question_text,
    records_of,
)
from helpers.contracts import place_among
from helpers.endpoint import AUDIT_ARGV

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.calibration import Report
from thirdviewbench.contracts.questions import NAME_RULE, Section
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.sessions import READER_RULE
from thirdviewbench.data.audit.call.classify import shipped
from thirdviewbench.data.audit.call.questions import question_source, question_texts
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import SetRun, report_of, run_beside
from thirdviewbench.data.audit.run import (
    audit,
    block_request,
    existing,
    first_request,
    plan,
)
from thirdviewbench.data.audit.walk.units import read_units

# Texts of the tests' set that no refusal may echo: a question, and two class descriptions.
A_TEXT = QUESTIONS.texts.find.questions["too_long"]
REPLY_TEXT = QUESTIONS.texts.find.choices["object"]["reply"]
NONE_TEXT = QUESTIONS.texts.find.choices["object"]["none"]

# A change to the set's document, in place.
Mutation = Callable[[dict[str, object]], None]

# A fault written into a set's text, where no change to the document reaches: a key given twice, a merge key, an unquoted yes, a tag.
Fault = Callable[[str], str]

# A candidate's changes on the first request: the object question and one of its classes, one leaf, one fixed-after class.
REWORDED_TEXTS: dict[tuple[Section, str, str], str | dict[str, str]] = {
    ("find", "questions", "object"): (
        "What is the reader pushing back on: the chat reply as shown, something written "
        "outside the chat as shown, or nothing?"
    ),
    ("find", "choices", "object"): {
        "reply": "The reader objects to how the chat reply itself is shown."
    },
    ("find", "questions", "too_long"): (
        "Does the reader call the block too long, by a cap or a screen or the ask? "
        "Judge the block the reader turn points at."
    ),
    ("find", "choices", "fixed_after"): {
        "yes": "The follow-up redid the thing as asked."
    },
}


def document() -> dict[str, object]:
    """The tests' set as a document, to change and write."""

    return question_document(QUESTIONS_FILE)


def section_texts(doc: dict[str, object], section: str) -> dict[str, object]:
    """One section of the document: its overall, its leaves, its questions and its choices."""

    texts = doc[section]
    assert isinstance(texts, dict)

    return texts


def section_table(doc: dict[str, object], section: str, kind: str) -> dict[str, object]:
    """One section's questions or choices table of the document."""

    table = section_texts(doc, section)[kind]
    assert isinstance(table, dict)

    return table


def written(tmp_path: Path, name: str, *mutations: Mutation) -> Path:
    """The tests' set with the mutations applied, in order, written under tmp_path as `name`."""

    doc = document()
    for mutation in mutations:
        mutation(doc)

    return question_file(tmp_path / name, doc)


def copied(tmp_path: Path, name: str) -> Path:
    """The tests' file copied byte for byte under tmp_path as `name`."""

    path = tmp_path / name
    shutil.copyfile(QUESTIONS_FILE, path)

    return path


def reworded(doc: dict[str, object]) -> None:
    """One find leaf in other words: a candidate's kind of change."""

    section_table(doc, "find", "questions")["too_long"] = (
        "Does the reader call the block too long, by a cap or a screen or the ask? "
        "Judge the block the reader turn points at."
    )


def reworded_everywhere(doc: dict[str, object]) -> None:
    """Two questions of each section and two class descriptions in other words."""

    for (section, kind, name), text in REWORDED_TEXTS.items():
        if isinstance(text, dict):
            choices = section_table(doc, section, kind)[name]
            assert isinstance(choices, dict)
            choices.update(text)
        else:
            section_table(doc, section, kind)[name] = text


def drop(section: str, kind: str, name: str, cls: str | None = None) -> Mutation:
    """A mutation that drops one question, one choice question, or one class of it."""

    def mutate(doc: dict[str, object]) -> None:
        table = section_table(doc, section, kind)
        if cls is None:
            del table[name]
        else:
            choices = table[name]
            assert isinstance(choices, dict)
            del choices[cls]

    return mutate


# The tests' set's find section, for the places the refusal cases name: its questions, its choice questions and the object question's classes.
FIND_QUESTIONS = section_table(document(), "find", "questions")


FIND_CHOICES = section_table(document(), "find", "choices")


OBJECT_CLASSES = section_table(document(), "find", "choices")["object"]


def put(
    section: str, kind: str, name: str, value: object, cls: str | None = None
) -> Mutation:
    """A mutation that sets one question's text, one choice question's classes, or one class's description."""

    def mutate(doc: dict[str, object]) -> None:
        table = section_table(doc, section, kind)
        if cls is None:
            table[name] = value
        else:
            choices = table[name]
            assert isinstance(choices, dict)
            choices[cls] = value

    return mutate


def top(key: str, value: object) -> Mutation:
    """A mutation that sets a top-level key."""

    def mutate(doc: dict[str, object]) -> None:
        doc[key] = value

    return mutate


def set_overall(section: str, value: object) -> Mutation:
    """A mutation that sets a section's overall declaration."""

    def mutate(doc: dict[str, object]) -> None:
        section_texts(doc, section)["overall"] = value

    return mutate


def with_leaf(section: str, leaf: str) -> Mutation:
    """A mutation that lists one more leaf under a section."""

    def mutate(doc: dict[str, object]) -> None:
        leaves = section_texts(doc, section)["leaves"]
        assert isinstance(leaves, list)
        leaves.append(leaf)

    return mutate


def drop_leaf(section: str, leaf: str) -> Mutation:
    """A mutation that takes one leaf off a section's list."""

    def mutate(doc: dict[str, object]) -> None:
        leaves = section_texts(doc, section)["leaves"]
        assert isinstance(leaves, list)
        leaves.remove(leaf)

    return mutate


def without(section: str, key: str) -> Mutation:
    """A mutation that drops one key of a section."""

    def mutate(doc: dict[str, object]) -> None:
        del section_texts(doc, section)[key]

    return mutate


def both(*mutations: Mutation) -> Mutation:
    """One mutation applying several, in order."""

    def mutate(doc: dict[str, object]) -> None:
        for mutation in mutations:
            mutation(doc)

    return mutate


def long_texts(path: Path) -> list[str]:
    """Every text of forty characters or more the file holds, which no refusal of it may echo."""

    found: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(key)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str) and len(node) >= 40:
            found.append(node)

    walk(question_document(path))

    return found


def set_text() -> str:
    """The tests' set as yaml writes it, every key once at a known indent and every text on one line, for a fault written into the text itself."""

    return question_text(document())


def reads(path: Path) -> bool:
    """Whether the file at `path` reads as a set, under the sha256 of its bytes: a refusal case's passing twin."""

    return question_source(path).sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def inserted(needle: str, line: str) -> Fault:
    """A fault that puts `line` before the first line holding `needle`."""

    def mutate(text: str) -> str:
        at = text.index(needle)
        return text[:at] + line + "\n" + text[at:]

    return mutate


def replaced(old: str, new: str) -> Fault:
    """A fault that rewrites the first `old` as `new`."""

    def mutate(text: str) -> str:
        assert old in text
        return text.replace(old, new, 1)

    return mutate


def replaced_block(start: str, end: str, new: str) -> Fault:
    """A fault that rewrites the text from the first `start` up to the `end` after it as `new`: one key with its whole value."""

    def mutate(text: str) -> str:
        begin = text.index(start)
        return text[:begin] + new + text[text.index(end, begin) :]

    return mutate


def line_of(text: str, needle: str) -> int:
    """The line, counted from one, of the first `needle` in the text."""

    return text[: text.index(needle)].count("\n") + 1


def set_file_text() -> str:
    """The tests' file's own text, folded block scalars and all, so a slip of the indentation or an alias reads as it would in a copy a hand edited."""

    return QUESTIONS_FILE.read_text(encoding="utf-8")


def aliased_key(text: str) -> str:
    """The find call's too_long text anchored, and an alias to it as a key of the questions with a null value: a whole question where a name is typed, refused by pydantic before any check of the names."""

    anchored = text.replace("    too_long: >-", "    too_long: &text >-", 1)

    return anchored.replace(
        "    said_twice: >-", "    *text : null\n    said_twice: >-", 1
    )


def report_args(records: Path, out: Path) -> list[str]:
    """The report command over one records file with the audit data's units file."""

    return [
        "audit",
        "report",
        "--questions",
        str(QUESTIONS_FILE),
        str(records),
        "--units",
        str(DATA / "units.jsonl"),
        "--out",
        str(out),
    ]


def test_the_file_given_by_questions_is_read_byte_for_byte_so_a_copy_asks_and_writes_the_same(
    tmp_path: Path,
) -> None:
    """The control: a byte-for-byte copy of the tests' set given by --questions reads as the same set under the same sha256, builds the same requests, and a run under each writes the same records and run record.

    The sha256 is the file's bytes', which every record carries, and the question texts'
    arithmetic is the same for both.
    """

    source = question_source(copied(tmp_path, "copy.yaml"))
    unit = a_unit(["A", "B"], ["C"])
    bare = options(tmp_path / "bare", clock=StillClock())
    under = replace(options(tmp_path / "under", clock=StillClock()), questions=source)

    bare_counts = audit(bare)
    under_counts = audit(under)

    assert bare.questions == QUESTIONS
    assert (source.texts, source.sha256) == (QUESTIONS.texts, QUESTIONS.sha256)
    assert source.sha256 == hashlib.sha256(QUESTIONS_FILE.read_bytes()).hexdigest()
    assert [
        first_request(unit, source).model_dump_json(),
        block_request(unit, source).model_dump_json(),
    ] == [
        first_request(unit, QUESTIONS).model_dump_json(),
        block_request(unit, QUESTIONS).model_dump_json(),
    ]
    bare_records = records_of(tmp_path / "bare")
    assert len(bare_records) == 6
    assert records_of(tmp_path / "under") == bare_records
    assert {r.questions_sha256 for r in bare_records} == {QUESTIONS.sha256}
    assert bare_counts.run == under_counts.run
    assert bare_counts.run.questions_sha256 == QUESTIONS.sha256
    assert question_texts(source) == bare_counts.run.question_texts


def test_a_candidate_asks_in_its_words_and_the_report_takes_its_length_from_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A candidate file rewords two questions and two class descriptions: the run asks in those words, every record and the run carry its sha256, and the report prints the candidate's length from the run record.

    The length moves with the words; the report blocks the records under the file's sha256.
    """

    file = written(tmp_path, "candidate.yaml", reworded_everywhere)
    source = question_source(file)
    out = tmp_path / "out"
    run = replace(options(out, clock=StillClock()), questions=source)
    unit = a_unit(["A"], [])

    counts = audit(run)
    args = build_parser().parse_args(
        report_args(out / "records.jsonl", tmp_path / "report.json")
    )
    args.run(args)
    table = capsys.readouterr().out

    own = question_texts(source)
    module = question_texts(QUESTIONS)
    assert (
        first_request(unit, source)
        .questions[1]
        .instructions.startswith("Does the reader call the block too long")
    )
    assert first_request(unit, QUESTIONS).questions[1].instructions == A_TEXT
    assert {r.questions_sha256 for r in records_of(out)} == {source.sha256}
    assert counts.run.questions_sha256 == source.sha256
    assert counts.run.question_texts == own
    assert own.find != module.find
    report = Report.model_validate_json((tmp_path / "report.json").read_text())
    (block,) = report.versions
    assert (block.questions_sha256, block.question_texts) == (source.sha256, own)
    assert (
        f"questions file 1 of the report, sha256 {source.sha256}, "
        f"prompts file sha256 {shipped().sha256}, "
        f"tokenizer words, reader rule {READER_RULE}, recorded 2, question texts "
        f"{own.find} characters"
    ) in table


@pytest.mark.parametrize("length", [64, 65], ids=["64 characters", "65 characters"])
def test_a_question_name_of_64_or_65_characters_runs_the_audit_and_the_report_which_names_it_by_number(
    length: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A candidate renaming a choice question to a 64- or 65-character name, within the name's own contract, runs the stand-in audit and the report whole.

    The table names the question by its number among the block's, never by the stored name, and
    the renderer holds no bound of its own over a name.
    """

    long_name = "q" + "x" * (length - 1)

    def renamed(doc: dict[str, object]) -> None:
        for kind in ("questions", "choices"):
            table = section_table(doc, "find", kind)
            table[long_name] = table.pop("fixed_after")

    file = written(tmp_path, "long.yaml", renamed)
    source = question_source(file)
    out = tmp_path / "out"
    units = tmp_path / "units.jsonl"
    units.write_text(
        (DATA / "units.jsonl")
        .read_text(encoding="utf-8")
        .replace("fixed_after", long_name),
        encoding="utf-8",
    )

    audit(replace(options(out, clock=StillClock()), questions=source))
    code, err = exit_and_stderr(
        [
            "audit",
            "report",
            "--questions",
            str(QUESTIONS_FILE),
            str(out / "records.jsonl"),
            "--units",
            str(units),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )
    table = capsys.readouterr().out

    assert (code, err) == (0, "")
    assert long_name not in table
    assert "question " in table
    assert long_name in (tmp_path / "report.json").read_text(encoding="utf-8")


def test_a_report_refuses_records_with_no_run_record_beside_them_or_one_of_another_file(
    tmp_path: Path,
) -> None:
    """The run record beside the records is where every block's question texts' lengths come from: a records file with no counts.json beside it, or one written under another questions file than the records say, is refused by name, by the command too."""

    source = question_source(written(tmp_path, "candidate.yaml", reworded))
    out = tmp_path / "out"
    audit(replace(options(out, clock=StillClock()), questions=source))
    records_file = out / "records.jsonl"
    counts = out / "counts.json"
    kept = counts.read_text(encoding="utf-8")
    units = read_units(DATA / "units.jsonl")
    other = question_source(
        written(
            tmp_path,
            "other.yaml",
            put("find", "questions", "in_pieces", "Is the block in pieces?"),
        )
    )
    report_out = tmp_path / "report.json"

    run = run_beside(records_file).run
    assert run.questions_sha256 == source.sha256
    counts.write_text(kept.replace(source.sha256, other.sha256), encoding="utf-8")
    mismatch = re.escape(
        "set records run 1: entry 1: asked under another questions file or prompts file "
        "than the run record beside the records says"
    )
    with pytest.raises(ValueError, match=mismatch):
        report_of(
            [
                SetRun(
                    Given("records"),
                    1,
                    read_records(records_file),
                    units,
                    run_beside(records_file),
                )
            ]
        )
    with pytest.raises(SystemExit, match=f"audit report: {mismatch}"):
        args = build_parser().parse_args(report_args(records_file, report_out))
        args.run(args)
    counts.unlink()
    missing = re.escape(f"{records_file.name} has no counts.json beside it")
    with pytest.raises(ValueError, match=missing):
        run_beside(records_file)
    with pytest.raises(SystemExit, match=f"audit report: {missing}"):
        args = build_parser().parse_args(report_args(records_file, report_out))
        args.run(args)
    assert not report_out.exists()


def test_a_report_refuses_a_record_asked_under_another_prompts_file_than_the_run_record_beside_it(
    tmp_path: Path,
) -> None:
    """A record whose prompts_sha256 is not the run record's names another prompts file: the report refuses it by entry, as it refuses another questions file, so records under different prompt wrappers never add up to one result.

    Before this pin the report took such a record in, grouping by the questions file alone.
    """

    source = question_source(written(tmp_path, "candidate.yaml", reworded))
    out = tmp_path / "out"
    audit(replace(options(out, clock=StillClock()), questions=source))
    records_file = out / "records.jsonl"
    units = read_units(DATA / "units.jsonl")
    lines = records_file.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert first["prompts_sha256"] == run_beside(records_file).run.prompts_sha256
    first["prompts_sha256"] = "f" * 64
    lines[0] = json.dumps(first)
    records_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=re.escape(
            "set records run 1: entry 1: asked under another questions file or prompts "
            "file than the run record beside the records says"
        ),
    ):
        report_of(
            [
                SetRun(
                    Given("records"),
                    1,
                    read_records(records_file),
                    units,
                    run_beside(records_file),
                )
            ]
        )


@pytest.mark.parametrize(
    ("broken", "fixed", "reason"),
    [
        (
            drop("find", "questions", "said_twice"),
            put(
                "find",
                "questions",
                "said_twice",
                "Does the reader say the block repeats itself?",
            ),
            "find.leaves.1: names a question the section lacks",
        ),
        (
            without("find", "overall"),
            put("find", "choices", "object", "Maybe.", "maybe"),
            "find.overall: Field required",
        ),
        (
            set_overall("find", {"question": "objection", "choice": "reply"}),
            set_overall("find", {"question": "object", "choice": "artifact"}),
            "find.overall.question: names a question the section lacks",
        ),
        (
            set_overall("find", {"question": "object", "choice": "maybe"}),
            set_overall("find", {"question": "object", "choice": "none"}),
            "find.overall.choice: names a class the question lacks",
        ),
        (
            set_overall("find", {"question": "object"}),
            set_overall("find", {"question": "object", "choice": "reply"}),
            "find.overall.choice: names no class of a choice question",
        ),
        (
            both(
                set_overall("find", {"question": "restated_rule", "choice": "yes"}),
                drop_leaf("find", "restated_rule"),
            ),
            both(
                set_overall("find", {"question": "restated_rule"}),
                drop_leaf("find", "restated_rule"),
            ),
            "find.overall.choice: names a class of a yes-or-no question",
        ),
        (
            with_leaf("find", "fixed_after"),
            drop_leaf("find", "restated_rule"),
            "find.leaves.10: names a choice question, where a leaf is a yes-or-no question",
        ),
        (
            with_leaf("find", "too_long"),
            drop_leaf("find", "too_long"),
            "find.leaves.10: names a leaf again",
        ),
        (
            set_overall("find", {"question": "restated_rule"}),
            both(
                set_overall("find", {"question": "restated_rule"}),
                drop_leaf("find", "restated_rule"),
            ),
            "find.leaves.9: names the overall question",
        ),
        (
            put("find", "questions", "pushback", "Does the reader push back?"),
            both(
                put("find", "questions", "pushback", "Does the reader push back?"),
                set_overall("find", {"question": "pushback"}),
            ),
            f"find.questions {place_among(FIND_QUESTIONS, 'pushback')}: is named pushback, the report's name for the overall, which only the section's overall question may take",
        ),
        (
            both(
                put("find", "questions", "pushback", "Does the reader push back?"),
                put("find", "choices", "pushback", {"yes": "Yes.", "no": "No."}),
            ),
            put("find", "choices", "object", "Maybe.", "maybe"),
            f"find.choices {place_among(FIND_CHOICES, 'pushback')}: names pushback, the report's name for the overall, which no choice question may take",
        ),
        (
            set_overall("find", {"question": "target_span"}),
            set_overall("find", {"question": "fixed_after", "choice": "yes"}),
            "find.overall.question: names a block question, which the first request never asks",
        ),
        (
            set_overall("find", {"question": "target"}),
            set_overall("find", {"question": "fixed_after", "choice": "yes"}),
            "find.overall.question: names a block question, which the first request never asks",
        ),
        (
            set_overall("find", {"question": "fix_ai", "choice": "none"}),
            set_overall("find", {"question": "object", "choice": "none"}),
            "find.overall.question: names a block question, which the first request never asks",
        ),
        (
            put("find", "choices", "object", "Nothing.", ""),
            put("find", "choices", "object", "Maybe.", "maybe"),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, '')}: not a name of the form a letter, then letters, digits, underscores or hyphens",
        ),
        (
            put("find", "choices", "object", "Itself.", "__proto__"),
            put("find", "choices", "object", "Maybe.", "may-be"),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, '__proto__')}: not a name of the form a letter, then letters, digits, underscores or hyphens",
        ),
        (
            put("find", "choices", "object", "Blank.", "  "),
            put("find", "choices", "object", "Maybe.", "maybe"),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, '  ')}: not a name of the form a letter, then letters, digits, underscores or hyphens",
        ),
        (
            put("find", "choices", "object", "Two words.", "re ply"),
            put("find", "choices", "object", "Maybe.", "maybe_2"),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, 're ply')}: not a name of the form a letter, then letters, digits, underscores or hyphens",
        ),
        (
            put("find", "questions", "  ", "Is the block blank?"),
            put("find", "questions", "aside", "Is the reply an aside?"),
            f"find.questions {place_among(FIND_QUESTIONS, '  ')}: not a name of the form a letter, then letters, digits, underscores or hyphens",
        ),
        (
            both(
                put("find", "questions", "object=reply", "Is the object the reply?"),
                with_leaf("find", "object=reply"),
            ),
            both(
                put("find", "questions", "object_reply", "Is the object the reply?"),
                with_leaf("find", "object_reply"),
            ),
            "find.leaves.10: String should match pattern '^[A-Za-z][A-Za-z0-9_-]*$'",
        ),
        (
            put("find", "questions", "2nd", "Is the block second?"),
            put("find", "questions", "second", "Is the block second?"),
            f"find.questions {place_among(FIND_QUESTIONS, '2nd')}: not a name of the form a letter, then letters, digits, underscores or hyphens",
        ),
        (
            with_leaf("find", "target_span"),
            drop_leaf("find", "said_twice"),
            "find.leaves.10: names a block question, asked once the overall reaches the gate and never every turn",
        ),
        (
            put("find", "questions", "target_2", "Is block 2 the one?"),
            put("find", "questions", "aside", "Is the reply an aside?"),
            f"find.questions {place_among(FIND_QUESTIONS, 'target_2')}: is named like a block answer, target_<n>, the record's own",
        ),
        (
            drop("find", "questions", "target_span"),
            put(
                "find",
                "questions",
                "target_span",
                "Does the turn push back on the whole span?",
            ),
            "find.questions: misses target_span, the whole-span block question",
        ),
        (
            put("find", "choices", "target", {"yes": "Yes.", "no": "No."}),
            put("find", "choices", "fixed_after", "Redone, in part.", "partial"),
            f"find.choices {place_among(FIND_CHOICES, 'target')}: names target, a yes-or-no block question",
        ),
        (
            drop("find", "choices", "fix_ai"),
            put("find", "choices", "fix_ai", "No block redoes it.", "none"),
            "find.choices: misses fix_ai, the fix question",
        ),
        (
            put("find", "choices", "fix_ai", "Maybe.", "maybe"),
            put("find", "choices", "fix_ai", "Block {number} redid it.", "block"),
            f"find.choices {place_among(FIND_CHOICES, 'fix_ai')}: offers other classes than block and none",
        ),
        (
            put("find", "choices", "fixed_after", {"yes": "Redone."}),
            put("find", "choices", "fixed_after", {"yes": "Redone.", "no": "Not."}),
            f"find.choices {place_among(FIND_CHOICES, 'fixed_after')}: offers fewer than the route's two classes",
        ),
        (
            put("find", "choices", "foo", {"a": "A.", "b": "B."}),
            put("find", "choices", "object", "Maybe.", "maybe"),
            f"find.choices {place_among(FIND_CHOICES, 'foo')}: names a question the section lacks",
        ),
        (
            put("find", "questions", "too_long", "   "),
            put("find", "questions", "too_long", "Is the block too long?"),
            f"find.questions {place_among(FIND_QUESTIONS, 'too_long')}: is blank",
        ),
        (
            put("find", "choices", "fix_ai", "", "none"),
            put("find", "choices", "fix_ai", "No block redoes it.", "none"),
            f"find.choices {place_among(FIND_CHOICES, 'fix_ai')}, {place_among(FIND_CHOICES['fix_ai'], 'none')}: is blank",
        ),
        (
            put(
                "find", "questions", "target", "Is this block one the reader points at?"
            ),
            put(
                "find",
                "questions",
                "target",
                "Is block {number} one the reader points at?",
            ),
            f"find.questions {place_among(FIND_QUESTIONS, 'target')}: holds no {{number}}, where the block's number goes",
        ),
        (
            put("find", "choices", "fix_ai", "The first block redone.", "block"),
            put(
                "find",
                "choices",
                "fix_ai",
                "Block {number}, the first redone.",
                "block",
            ),
            f"find.choices {place_among(FIND_CHOICES, 'fix_ai')}, {place_among(FIND_CHOICES['fix_ai'], 'block')}: holds no {{number}}, where the block's number goes",
        ),
        (
            put("find", "questions", "too_long", 3),
            put("find", "questions", "too_long", "Is the block too long?"),
            f"find.questions {place_among(FIND_QUESTIONS, 'too_long')}: Input should be a valid string",
        ),
        (
            top("extra", "x"),
            put("find", "choices", "object", "Maybe.", "maybe"),
            f"{place_among(document(), 'extra')}: Extra inputs are not permitted",
        ),
    ],
    ids=[
        "a leaf naming no question",
        "a section without its overall",
        "an overall naming no question",
        "an overall naming a class the question lacks",
        "an overall of a choice question with no class",
        "a class for a yes-or-no overall",
        "a leaf naming a choice question",
        "a leaf named twice",
        "a yes-or-no overall left among the leaves",
        "a helper under the report's name for the overall",
        "a choice question under the report's name for the overall",
        "the whole-span question as the overall",
        "the per-block question as the overall",
        "the fix question as the overall",
        "a class named nothing",
        "a class named __proto__",
        "a class named blank",
        "a class named with a space",
        "a question named blank",
        "a leaf named like a question=class row",
        "a question named from a digit",
        "a block question as a leaf",
        "a question named like a block answer",
        "the whole-span question omitted",
        "the per-block question as a choice",
        "the fix question's classes omitted",
        "a class the fix question cannot offer",
        "a choice question of one class",
        "a choice question the section never asks",
        "a blank question",
        "a blank class description",
        "a per-block question with no place for the number",
        "a per-block class with no place for the number",
        "a text that is no string",
        "a key outside the contract",
    ],
)
def test_a_file_outside_the_contract_is_refused_by_name_never_by_a_text_where_its_twin_passes(
    broken: Mutation, fixed: Mutation, reason: str, tmp_path: Path
) -> None:
    """Each shape outside the contract is refused naming the file and the place, never a text, and the same file with the fault mended is read; a refusal of the set's own rules comes through the contract as a value error.

    A stray key is said by its place among the keys and a name outside the form by its place, the
    key's or the name's text absent.

    The twins carry the controls: a helper question added, an extra class, a leaf dropped, an
    overall moved to another class or to a helper named pushback pass.
    """

    bad = written(tmp_path, "bad.yaml", broken)
    good = written(tmp_path, "good.yaml", fixed)

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    written_texts = long_texts(bad)
    assert str(refusal.value) == f"{bad.name}: {reason}"
    assert len(written_texts) >= 15
    assert not any(text in str(refusal.value) for text in written_texts)
    assert reads(good)


def broken(tmp_path: Path) -> Path:
    """A file under tmp_path that is no YAML."""

    path = tmp_path / "broken.yaml"
    path.write_text("find: a: b\n", encoding="utf-8")

    return path


def test_a_file_that_is_no_yaml_is_refused_by_kind_at_its_mark_never_by_a_text(
    tmp_path: Path,
) -> None:
    """A file that is no YAML is refused by the file's name, the error's kind and its mark, and no refusal echoes a text."""

    path = broken(tmp_path)

    with pytest.raises(ValueError) as refusal:
        question_source(path)

    assert str(refusal.value) == f"{path.name}: YAML: ScannerError at line 1, column 8"
    assert A_TEXT not in str(refusal.value)


def test_a_resume_under_another_file_is_refused_both_ways_and_the_same_file_resumes(
    tmp_path: Path,
) -> None:
    """Records asked under one set are never extended under another: the tests' set against a candidate and the candidate against the tests' set are refused by sha256, two candidates alike.

    The tests' file's byte-for-byte copy resumes its records.
    """

    candidate = question_source(written(tmp_path, "candidate.yaml", reworded))
    changed = question_source(
        written(
            tmp_path,
            "changed.yaml",
            reworded,
            put("find", "questions", "in_pieces", "Is the block in pieces?"),
        )
    )
    copy = question_source(copied(tmp_path, "copy.yaml"))
    bare = options(tmp_path / "bare", clock=StillClock())
    under = replace(
        options(tmp_path / "under", clock=StillClock()), questions=candidate
    )
    audit(bare)
    audit(under)

    resumed_elsewhere = r"records\.jsonl:\d+: written under another questions file or prompts file: a new --out"

    with pytest.raises(ValueError, match=resumed_elsewhere):
        existing(replace(bare, questions=candidate))
    with pytest.raises(ValueError, match=resumed_elsewhere):
        existing(replace(under, questions=QUESTIONS))
    with pytest.raises(ValueError, match=resumed_elsewhere):
        plan(replace(under, questions=changed))

    assert len(existing(under)) == 6
    assert len(existing(bare)) == 6
    assert len(existing(replace(bare, questions=copy))) == 6
    assert plan(under).units == 0


def test_the_audit_sends_the_candidates_wording_where_the_bare_run_sends_the_tests_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The requests the classify stand-in reads under a candidate differ from the bare run's exactly where the candidate reworded, once per request that asks the text, every other text the same.

    The candidate rewords the object question and one of its classes, one leaf and one fixed-after
    class, so the first request is covered. A routing that built any request from the tests'
    set would pass every other pin.
    """

    candidate = question_source(
        written(tmp_path, "candidate.yaml", reworded_everywhere)
    )
    sent: dict[str, list[str]] = {}
    for name, source in (("bare", QUESTIONS), ("under", candidate)):
        counts_folder = tmp_path / f"{name}-counts"
        counts_folder.mkdir()
        monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
        audit(
            replace(
                options(
                    tmp_path / name, paths=(LOGS / "one.jsonl",), clock=StillClock()
                ),
                questions=source,
            )
        )
        requests = [
            json.loads(line)
            for line in (counts_folder / "requests.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        sent[name] = [
            text
            for request in requests
            for question in request["questions"]
            for text in (
                question["instructions"],
                *(c["description"] for c in question.get("choices", [])),
            )
        ]

    bare_records = records_of(tmp_path / "bare")
    detailed = sum(record.find.requests > 1 for record in bare_records)
    expected = {}
    for (section, kind, name), text in REWORDED_TEXTS.items():
        baseline = QUESTIONS.texts.sections()[section]
        if isinstance(text, str):
            pair = (baseline.questions[name], text)
        else:
            ((cls, candidate),) = text.items()
            pair = (baseline.choices[name][cls], candidate)

        # A first-request text goes out once per record.
        expected[pair] = len(bare_records)
    reworded_pairs = set(expected)
    candidate_texts = [candidate for _, candidate in reworded_pairs]
    differing = [
        (bare, under)
        for bare, under in zip(sent["bare"], sent["under"], strict=True)
        if bare != under
    ]
    assert len(sent["bare"]) == len(sent["under"]) > 80
    assert [t in sent["bare"] for t in candidate_texts] == [False] * 4
    assert [t in sent["under"] for t in candidate_texts] == [True] * 4
    assert (len(bare_records), detailed) == (4, 1)
    assert {pair: differing.count(pair) for pair in reworded_pairs} == expected
    assert len(differing) == sum(expected.values())


def test_two_files_over_the_same_units_are_two_report_blocks_in_either_order(
    tmp_path: Path,
) -> None:
    """Two question files over the same units, their records concatenated, keep both files' records keyed by source, and as two sets their blocks stand apart under their sha256s in either order.

    The report reads one run's records at a time, against the run record beside them, so the
    command refuses the concatenation by name: with no run record beside it, or with one file's.
    """

    first = question_source(written(tmp_path, "first.yaml", reworded))
    second = question_source(
        written(
            tmp_path,
            "second.yaml",
            put("find", "questions", "in_pieces", "Is the block in pieces?"),
        )
    )
    for name, source in (("first", first), ("second", second)):
        audit(
            replace(
                options(
                    tmp_path / name, paths=(LOGS / "one.jsonl",), clock=StillClock()
                ),
                questions=source,
            )
        )
    lines = {
        name: (tmp_path / name / "records.jsonl").read_text(encoding="utf-8")
        for name in ("first", "second")
    }
    both = tmp_path / "both" / "records.jsonl"
    both.parent.mkdir()
    units = read_units(DATA / "units.jsonl")
    shas = {"first": first.sha256, "second": second.sha256}

    for order in (("first", "second"), ("second", "first")):
        both.write_text(lines[order[0]] + lines[order[1]], encoding="utf-8")
        records = read_records(both)
        runs = [
            SetRun(
                Given(name),
                1,
                read_records(tmp_path / name / "records.jsonl"),
                units,
                run_beside(tmp_path / name / "records.jsonl"),
            )
            for name in order
        ]
        report = report_of(runs)
        assert len(records) == 8
        assert [block.questions_sha256 for block in report.versions] == [
            shas[name] for name in order
        ]
        assert [(block.set, block.recorded) for block in report.versions] == [
            (name, 1) for name in order
        ]
        both.with_name("counts.json").unlink(missing_ok=True)
        with pytest.raises(SystemExit) as refusal:
            args = build_parser().parse_args(
                report_args(both, tmp_path / "report.json")
            )
            args.run(args)
        assert str(refusal.value) == (
            f"audit report: {both.name} has no counts.json beside it, the audit's record "
            "of the run, which carries the question texts' lengths and what the set measures"
        )
        shutil.copyfile(
            tmp_path / order[0] / "counts.json", both.with_name("counts.json")
        )
        with pytest.raises(SystemExit) as mismatch:
            args = build_parser().parse_args(
                report_args(both, tmp_path / "report.json")
            )
            args.run(args)
        assert str(mismatch.value) == (
            "audit report: set records run 1: entry 5: asked under another questions "
            "file or prompts file than the run record beside the records says"
        )
        assert shas[order[1]] not in str(mismatch.value)
    assert len(read_records(tmp_path / "first" / "records.jsonl")) == 4


def test_a_resume_reads_the_source_from_every_line_so_a_file_of_voided_records_refuses_another(
    tmp_path: Path,
) -> None:
    """A records file whose every record was voided, nothing standing, still names its source on each line, the voiding line included: a run under another file is refused, where the same file resumes and audits the turn afresh."""

    first = question_source(written(tmp_path, "first.yaml", reworded))
    other = question_source(
        written(
            tmp_path,
            "other.yaml",
            put("find", "questions", "in_pieces", "Is the block in pieces?"),
        )
    )
    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    lines = ONE.splitlines(keepends=True)
    log.write_bytes(b"".join(lines[:3]))
    run = replace(options(out, paths=(log,), clock=StillClock()), questions=first)

    audit(run)
    log.write_bytes(
        b"".join(lines[:3]).replace(
            b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
        )
        + lines[3]
    )
    again = audit(run)

    kinds = [
        json.loads(line)["kind"]
        for line in (out / "records.jsonl").read_text().splitlines()
    ]
    assert (again.turns, kinds, read_records(out / "records.jsonl")) == (
        0,
        ["record", "voided"],
        [],
    )
    with pytest.raises(
        ValueError,
        match=r"records\.jsonl:\d+: written under another questions file or prompts file",
    ):
        plan(replace(run, questions=other))
    assert plan(run).units == 1


def test_the_command_line_reads_the_file_before_any_work_and_refuses_one_outside_the_contract_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`audit run --questions FILE` reads and checks the file as the units file is read, so a dry run refuses a bad file with exit 2 and the file's name, and plans under a good one; the help names the flag as required."""

    bad = written(tmp_path, "bad.yaml", drop("find", "questions", "object"))
    good = written(tmp_path, "good.yaml", reworded)
    out = tmp_path / "out"

    with pytest.raises(SystemExit) as refusal:
        build_parser().parse_args(
            [
                "audit",
                "run",
                "--questions",
                str(bad),
                str(LOGS),
                *AUDIT_ARGV,
                "--out",
                str(out),
                "--dry-run",
            ]
        )
    err = capsys.readouterr().err
    args = build_parser().parse_args(
        [
            "audit",
            "run",
            "--questions",
            str(good),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--dry-run",
        ]
    )
    args.run(args)
    planned = capsys.readouterr().out
    with pytest.raises(SystemExit) as shown:
        build_parser().parse_args(
            ["audit", "run", "--questions", str(QUESTIONS_FILE), "--help"]
        )

    assert refusal.value.code == 2
    assert (
        f"--questions: {bad.name}: find.choices {place_among(FIND_CHOICES, 'object')}: names a question the section lacks"
    ) in err
    assert A_TEXT not in err
    assert re.match(r"^plan: \d+ sessions, \d+ selected, 6 units for ", planned)
    assert not out.exists()
    assert shown.value.code == 0
    assert "--questions FILE" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    ("fault", "fixed", "marker", "kind", "column"),
    [
        (
            inserted("    said_twice:", "    too_long: Is the block too long?"),
            inserted("    said_twice:", "    aside: Is the block an aside?"),
            "    too_long: Is the block too long?",
            "a key given twice",
            5,
        ),
        (
            inserted("    said_twice:", "    <<: {aside: An aside.}"),
            inserted("    said_twice:", "    aside: Is the block an aside?"),
            "    <<:",
            "the merge key << is not allowed",
            5,
        ),
        (
            replaced("      'yes':", "      yes:"),
            replaced("      'yes':", '      "yes":'),
            "      yes:",
            "a mapping key must be a plain string",
            7,
        ),
        (
            replaced("    fixed_after: ", "    fixed_after: !!python/name:os.system "),
            replaced("    fixed_after: ", "    fixed_after: !!str "),
            "!!python/name:os.system",
            "a tag the loader does not know",
            18,
        ),
        (
            replaced("    too_long: ", "    too_long: !!int "),
            replaced("    too_long: ", "    too_long: !!str "),
            "!!int",
            "a !!int value could not be built from its text",
            15,
        ),
        (
            replaced_block(
                "    too_long: ",
                "    said_twice: ",
                "    too_long: !!str {=: demo, =: duplicate}\n",
            ),
            replaced_block(
                "    too_long: ", "    said_twice: ", "    too_long: !!str demo\n"
            ),
            "!!str {=",
            "a scalar tag over a mapping or a sequence",
            15,
        ),
    ],
    ids=[
        "a key given twice",
        "a merge key",
        "an unquoted yes as a key",
        "a tag the loader does not know",
        "a tagged scalar the constructor cannot build from its text",
        "a !!str over a mapping, which once read as its value key past the key checks",
    ],
)
def test_a_file_the_strict_loader_refuses_is_named_by_line_column_and_kind_never_by_a_text_where_its_twin_passes(
    fault: Fault,
    fixed: Fault,
    marker: str,
    kind: str,
    column: int,
    tmp_path: Path,
) -> None:
    """A loader that folded a key given twice, merged a merge key, read an unquoted yes as a key or took a tagged scalar would read another set than the file shows: each is refused by kind at its place, the text absent, and the mended file is read."""

    base = set_text()
    broken = fault(base)
    bad = tmp_path / "bad.yaml"
    bad.write_text(broken, encoding="utf-8")
    good = tmp_path / "good.yaml"
    good.write_text(fixed(base), encoding="utf-8")
    reason = f"YAML: {kind} at line {line_of(broken, marker)}, column {column}"

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    assert str(refusal.value) == f"{bad.name}: {reason}"
    assert A_TEXT not in str(refusal.value)
    assert reads(good)


def test_a_yaml_set_under_leaves_is_refused_where_the_same_leaves_as_a_list_read_in_file_order(
    tmp_path: Path,
) -> None:
    """A !!set under leaves would pass lax validation as a list in hash order, so one file under one sha would give the report two row orders under two hash seeds: strict validation refuses it at its place.

    The same three leaves as a list read in the file's order.
    """

    base = set_text()
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        replaced_block(
            "  leaves:\n",
            "  questions:\n",
            "  leaves: !!set {too_long, said_twice, too_dense}\n",
        )(base),
        encoding="utf-8",
    )
    good = tmp_path / "good.yaml"
    good.write_text(
        replaced_block(
            "  leaves:\n",
            "  questions:\n",
            "  leaves: [too_long, said_twice, too_dense]\n",
        )(base),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    assert (
        str(refusal.value) == f"{bad.name}: find.leaves: Input should be a valid list"
    )
    assert question_source(good).texts.find.leaves == [
        "too_long",
        "said_twice",
        "too_dense",
    ]


def test_a_text_as_base64_bytes_is_refused_where_the_text_in_the_clear_passes(
    tmp_path: Path,
) -> None:
    """A !!binary text would pass lax validation as its decoded text, which the file never shows: strict validation refuses it at its place, where the same text in the clear reads."""

    base = set_text()
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        replaced_block(
            "    too_long: ",
            "    said_twice: ",
            "    too_long: !!binary SXMgdGhlIGJsb2NrIHRvbyBsb25nPw==\n",
        )(base),
        encoding="utf-8",
    )
    good = tmp_path / "good.yaml"
    good.write_text(
        replaced_block(
            "    too_long: ",
            "    said_twice: ",
            "    too_long: Is the block too long?\n",
        )(base),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    assert (
        str(refusal.value)
        == f"{bad.name}: find.questions {place_among(FIND_QUESTIONS, 'too_long')}: Input should be a valid string"
    )
    assert A_TEXT not in str(refusal.value)
    assert question_source(good).texts.find.questions["too_long"] == (
        "Is the block too long?"
    )


@pytest.mark.parametrize(
    ("planted", "kind", "column", "digits"),
    [
        ("1" + ":1" * 1200, "ConstructorError", "15", "1:1:1"),
        (
            "[" * 2000 + f'"{A_TEXT}"' + "]" * 2000,
            "the reader raised RecursionError",
            r"\d+",
            "[[[",
        ),
    ],
    ids=["a sexagesimal int of 1201 places", "a text 2000 flow sequences deep"],
)
def test_an_error_pyyaml_raises_without_the_loaders_own_mark_is_named_by_kind_at_its_place_never_by_the_text(
    planted: str, kind: str, column: str, digits: str, tmp_path: Path
) -> None:
    """PyYAML refuses a sexagesimal int of over a thousand places with a ConstructorError carrying a context mark alone, and a nesting past the interpreter's depth with a RecursionError at the reader's mark: each is named by kind at its line and column.

    The planted text and digits are absent from both refusals.

    The nesting's column is where the interpreter's stack ran out, which moves with the caller's
    depth, so its digits are matched and not pinned; the sexagesimal's is the scalar's start.
    """

    base = set_text()
    broken = replaced_block(
        "    too_long: ", "    said_twice: ", f"    too_long: {planted}\n"
    )(base)
    bad = tmp_path / "bad.yaml"
    bad.write_text(broken, encoding="utf-8")
    good = tmp_path / "good.yaml"
    good.write_text(base, encoding="utf-8")
    line = line_of(broken, planted[:3])

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    assert re.fullmatch(
        rf"{re.escape(bad.name)}: YAML: {re.escape(kind)} at line {line}, column {column}",
        str(refusal.value),
    )
    assert digits not in str(refusal.value)
    assert A_TEXT not in str(refusal.value)
    assert reads(good)


@pytest.mark.parametrize(
    ("fault", "place", "planted"),
    [
        (
            replaced(
                "      Does reader 1 say the block is too long: over a cap",
                "    Does reader 1 say the block is too long: over a cap",
            ),
            f"find.questions {place_among(FIND_QUESTIONS, 'Does reader 1 say the block is too long', before='said_twice')}",
            "Does reader 1 say the block is too long",
        ),
        (
            replaced(
                "        Reader 1 objects to how the chat reply itself is shown: its length",
                "      Reader 1 objects to how the chat reply itself is shown: its length",
            ),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, 'Reader 1 objects to how the chat reply itself is shown', before='artifact')}",
            "Reader 1 objects to how the chat reply itself is shown",
        ),
    ],
    ids=[
        "a question line de-indented by two spaces",
        "a class description line de-indented by two spaces",
    ],
)
def test_a_text_that_slipped_into_a_names_place_is_refused_by_the_place_never_by_the_text(
    fault: Fault, place: str, planted: str, tmp_path: Path
) -> None:
    """A text line of a copy of the tests' file de-indented by two spaces becomes a key where a question or a class name is typed: each is refused by its place alone.

    Each was once refused with the text printed whole; the untouched copy reads.
    """

    base = set_file_text()
    bad = tmp_path / "bad.yaml"
    bad.write_text(fault(base), encoding="utf-8")
    good = tmp_path / "good.yaml"
    good.write_text(base, encoding="utf-8")

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    assert (
        str(refusal.value) == f"{bad.name}: {place}: not a name of the form {NAME_RULE}"
    )
    assert planted not in str(refusal.value)
    assert A_TEXT not in str(refusal.value)
    assert reads(good)


@pytest.mark.parametrize(
    "escape",
    ['"Ready \\uD83D\\uDE03?"', '"\\uD800"'],
    ids=["an escaped surrogate pair", "a lone escaped surrogate"],
)
def test_a_surrogate_code_point_written_by_an_escape_is_refused_at_its_mark(
    escape: str, tmp_path: Path
) -> None:
    """A quoted escape can write a surrogate code point into a text, which the loader and the contract once passed and the first request's JSON serialization then refused, after the file had been accepted: the loader refuses it at the scalar's mark.

    The text is absent from the refusal.
    """

    broken = replaced_block(
        "    too_long: ", "    said_twice: ", f"    too_long: {escape}\n"
    )(set_text())
    bad = tmp_path / "bad.yaml"
    bad.write_text(broken, encoding="utf-8")

    with pytest.raises(ValueError) as refusal:
        question_source(bad)

    assert str(refusal.value) == (
        f"{bad.name}: YAML: a surrogate code point at line "
        f"{line_of(broken, f'too_long: {escape}')}, column 15"
    )
    assert "Ready" not in str(refusal.value)


@pytest.mark.parametrize(
    "written",
    ['"Ready \\U0001F603?"', "Ready \U0001f603?"],
    ids=["the code point escaped whole", "the character itself"],
)
def test_a_character_past_the_basic_plane_reads_and_serializes_as_the_escape_and_as_itself(
    written: str, tmp_path: Path
) -> None:
    """The controls of the surrogate refusal: the same character written as one escape of the whole code point or as itself reads as the text and goes out in the first request's JSON."""

    good = tmp_path / "good.yaml"
    good.write_text(
        replaced_block(
            "    too_long: ", "    said_twice: ", f"    too_long: {written}\n"
        )(set_text()),
        encoding="utf-8",
    )

    source = question_source(good)
    sent = json.loads(first_request(a_unit(["A"]), source).model_dump_json())

    assert source.texts.find.questions["too_long"] == "Ready \U0001f603?"
    assert "Ready \U0001f603?" in [q["instructions"] for q in sent["questions"]]


def test_the_question_module_imports_without_root_check_so_the_audit_carries_no_numpy() -> (
    None
):
    """The strict loader lives in strict_yaml, so importing the question module alone, in a fresh interpreter, loads neither data.build.check nor numpy, which the root check needs and the audit never did.

    An import of the loader through data.build.check would bring both back silently.
    """

    probe = (
        "import sys, thirdviewbench.data.audit.call.questions; "
        "print(sorted(name for name in sys.modules "
        "if name in {'thirdviewbench.data.build.check', 'numpy'}))"
    )

    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )

    assert done.stdout.strip() == "[]"


@pytest.mark.parametrize("name", ["absent.json", "absent.yml"])
def test_a_path_under_another_suffix_is_refused_by_the_suffix_before_any_read(
    name: str, tmp_path: Path
) -> None:
    """A path that is no .yaml file is refused by its suffix alone, before the file is opened: the path is absent, so an implementation that read first would fail with FileNotFoundError in its place."""

    path = tmp_path / name

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"{path.name}: a question set is a .yaml file, which this is not"
        ),
    ):
        question_source(path)

    assert not path.exists()


@pytest.mark.parametrize(
    ("fault", "reason", "planted"),
    [
        (
            replaced(
                "        Reader 1 objects to how nothing is shown: a new task",
                "    Reader 1 objects to how nothing is shown: a new task",
            ),
            f"find.choices {place_among(FIND_CHOICES, NONE_TEXT, before='fixed_after')}: Input should be a valid dictionary",
            NONE_TEXT,
        ),
        (
            inserted("    said_twice: >-", f'    "{A_TEXT}":'),
            f"find.questions {place_among(FIND_QUESTIONS, A_TEXT, before='said_twice')}: Input should be a valid string",
            A_TEXT,
        ),
        (
            inserted("      artifact: >-", f'      "{REPLY_TEXT}":'),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, REPLY_TEXT, before='artifact')}: Input should be a valid string",
            REPLY_TEXT,
        ),
        (
            inserted("      artifact: >-", f'      "{REPLY_TEXT}": true'),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, REPLY_TEXT, before='artifact')}: Input should be a valid string",
            REPLY_TEXT,
        ),
        (
            aliased_key,
            f"find.questions {place_among(FIND_QUESTIONS, A_TEXT, before='said_twice')}: Input should be a valid string",
            A_TEXT,
        ),
        (
            inserted("      artifact: >-", '      "[key]":'),
            f"find.choices {place_among(FIND_CHOICES, 'object')}, {place_among(OBJECT_CLASSES, '[key]', before='artifact')}: Input should be a valid string",
            "[key]",
        ),
    ],
    ids=[
        "a class line de-indented from eight spaces to four",
        "a question text as a key with a null value",
        "a class text as a key with a null value",
        "a class text as a key with a boolean value",
        "an anchored question as a key",
        "a key spelled like pydantic's marker for a refused key",
    ],
)
def test_a_key_the_file_wrote_is_named_by_its_place_in_every_pydantic_error_on_both_streams(
    fault: Fault,
    reason: str,
    planted: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A text where a key is typed, with a value pydantic refuses before the names are checked, once printed whole in the location: every such key is said by its place among its mapping's keys, through read_set and through `audit run --questions`.

    Nothing of the text reaches stdout or stderr. The slips: a class description line de-indented
    from eight spaces to four, a question text or a class text as a key with a null or a boolean
    value, and an anchored question aliased as a key.
    """

    base = set_file_text()
    bad = tmp_path / "bad.yaml"
    bad.write_text(fault(base), encoding="utf-8")
    out = tmp_path / "out"

    with pytest.raises(ValueError) as refusal:
        question_source(bad)
    with pytest.raises(SystemExit) as exit_code:
        build_parser().parse_args(
            [
                "audit",
                "run",
                "--questions",
                str(bad),
                str(LOGS),
                *AUDIT_ARGV,
                "--out",
                str(out),
                "--dry-run",
            ]
        )
    streams = capsys.readouterr()

    assert str(refusal.value) == f"{bad.name}: {reason}"
    assert exit_code.value.code == 2
    assert f"--questions: {bad.name}: {reason}" in streams.err
    assert streams.out == ""
    assert planted[:40] not in streams.out + streams.err + str(refusal.value)
    assert A_TEXT not in streams.err + str(refusal.value)
    assert not out.exists()

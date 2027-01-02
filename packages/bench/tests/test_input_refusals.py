"""Every reader the view removal touched refuses a malformed input by the file's name, the line when there is one, and the kind: one line, never a path, never a traceback, nothing written.

The tune's JSON reader, the loop and the lock readers, the rounds log, records.jsonl, counts.json
and the question set loader, each over an absolute path under a folder the line never names: a
truncated document, bytes that are no UTF-8, a document of the wrong shape, a missing field, a
stray key, a missing file and a folder in the file's place; and the command tree's one boundary,
which ends a run on that line with the output folder absent.
"""

import errno
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE
from helpers.tune import given, loop_stub, truths_of
from helpers.tune_loop import (
    FUNCTIONS,
    brief,
    frozen_and_locked,
    pair,
    round_zero,
    selftest,
    shadow_pairs,
    world,
)

from thirdviewbench.arguments import placed_at
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.questions import QuestionSet
from thirdviewbench.contracts.tune.brief import Bundle, Validation
from thirdviewbench.contracts.tune.gate import GateVerdict
from thirdviewbench.contracts.tune.inputs import Runs
from thirdviewbench.contracts.tune.locks import Lock
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import run_beside
from thirdviewbench.data.audit.walk.known import read_known
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.tune import commands
from thirdviewbench.data.tune.access import read_question_set
from thirdviewbench.data.tune.constants import FIND
from thirdviewbench.data.tune.loop import pins_of, read_loop, sessions_of
from thirdviewbench.data.tune.round.validate import problem_words
from thirdviewbench.data.tune.util import (
    identity_of_document,
    read_identified,
    read_lines,
    read_record,
    record_file,
)
from thirdviewbench.readers.json_line import loaded_json
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.readers.refused import PlacedError, one_line

# A reader of one kind over the file at the path given.
type Reader = Callable[[Path], object]

# One planted input: the file's name, its bytes, the reader, and the line the refusal opens with; the line is the whole refusal when it ends with a period.
CASES = [
    pytest.param(
        "runs.json",
        b'{"units": "u.jsonl", "records": {"find": [',
        lambda path: read_record(Runs, given(path)),
        "runs.json: json_invalid",
        id="a tune record truncated",
    ),
    pytest.param(
        "runs.json",
        b"\xff\xfe{}",
        lambda path: read_record(Runs, given(path)),
        "runs.json: json_invalid",
        id="a tune record that is no UTF-8",
    ),
    pytest.param(
        "runs.json",
        b"[1, 2]\n",
        lambda path: read_record(Runs, given(path)),
        "runs.json: no JSON object",
        id="a tune record that opens with an array",
    ),
    pytest.param(
        "runs.json",
        b'{"units": "u.jsonl"}\n',
        lambda path: read_record(Runs, given(path)),
        "runs.json: records: Field required",
        id="a tune record short of a field",
    ),
    pytest.param(
        "runs.json",
        b'{"units": "u.jsonl", "records": {"find": ["a.jsonl"]}, "note": "a sentence"}\n',
        lambda path: read_record(Runs, given(path)),
        "runs.json: key 3 of 3: Extra inputs are not permitted",
        id="a tune record with a stray key, said by its place",
    ),
    pytest.param(
        "loop.json",
        b'{"id": "',
        lambda path: read_identified(Loop, given(path), "the loop"),
        "loop.json: json_invalid",
        id="the loop truncated",
    ),
    pytest.param(
        "lock.json",
        b"\xff",
        lambda path: read_identified(Lock, given(path), "the lock"),
        "lock.json: json_invalid",
        id="the lock that is no UTF-8",
    ),
    pytest.param(
        "rounds.jsonl",
        b'{}\n{"loop": \n',
        lambda path: read_lines(RoundRecord, given(path)),
        "rounds.jsonl:1: loop: Field required",
        id="the rounds log short of a field on its first line",
    ),
    pytest.param(
        "rounds.jsonl",
        b'{"loop": "'
        + b"ab" * 32
        + b'", "round": 1, "written_at": "2026-01-01T00:00:00+00:00", "sections": {}}\n{"loop": \n',
        lambda path: read_lines(RoundRecord, given(path)),
        "rounds.jsonl:1: ",
        id="the rounds log with a line its own validator refuses",
    ),
    pytest.param(
        "records.jsonl",
        b'{"kind": "record"',
        read_records,
        "records.jsonl:1: json_invalid",
        id="records.jsonl truncated",
    ),
    pytest.param(
        "records.jsonl",
        b"\xff\n",
        read_records,
        "records.jsonl:1: json_invalid",
        id="records.jsonl that is no UTF-8",
    ),
    pytest.param(
        "records.jsonl",
        b'{"kind": "voided"}\n',
        read_records,
        "records.jsonl:1: session_id: Field required",
        id="a voiding line short of a field",
    ),
    pytest.param(
        "records.jsonl",
        b'{"kind": "record", "session_id": "11111111-1111-4111-8111-111111111111"}\n\n{"kind": "record"\n',
        read_records,
        "records.jsonl:1: path: Field required",
        id="a record line short of a field, before a later line that is no JSON",
    ),
    pytest.param(
        "set.yaml",
        b"find: [",
        lambda path: read_set(path, QuestionSet),
        "set.yaml: YAML: ",
        id="a question set truncated",
    ),
    pytest.param(
        "set.yaml",
        b"\xff\xfe",
        lambda path: read_set(path, QuestionSet),
        "set.yaml: ",
        id="a question set that is no UTF-8",
    ),
    pytest.param(
        "set.yaml",
        b"- 1\n",
        lambda path: read_set(path, QuestionSet),
        "set.yaml: ",
        id="a question set that is a list",
    ),
]


def refused_by(reader: Reader, path: Path) -> str:
    """The one line the reader refuses the file at `path` with."""

    with pytest.raises(ValueError) as refusal:
        reader(path)

    return str(refusal.value)


def one_line_without_a_path(line: str, folder: Path) -> None:
    """The refusal is one line, names neither the folder nor any path, and quotes no sentence a planted file holds."""

    assert "\n" not in line
    assert str(folder) not in line
    assert "/" not in line
    assert "a sentence" not in line


@pytest.mark.parametrize(("name", "content", "reader", "opening"), CASES)
def test_a_malformed_input_is_refused_by_the_files_name_the_line_and_the_kind_never_a_path(
    name: str, content: bytes, reader: Reader, opening: str, tmp_path: Path
) -> None:
    """Each planted input, over an absolute path, ends in one line that opens with the file's name, the line number when the file has lines, and the kind or the place by position; the folder is never named."""

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    path = folder / name
    path.write_bytes(content)
    if name == "records.jsonl":
        (folder / "counts.json").write_bytes(b"{}\n")

    line = refused_by(reader, path)

    assert line.startswith(opening)
    one_line_without_a_path(line, folder)


def test_a_counts_json_that_is_malformed_or_short_of_a_field_is_refused_by_its_name(
    tmp_path: Path,
) -> None:
    """counts.json beside the records: truncated it is json_invalid, empty it is short of its first field, gone it is named as missing, each by the file's name alone."""

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    records = folder / "records.jsonl"
    records.write_bytes(b"")
    counts = folder / "counts.json"

    counts.write_bytes(b'{"sessions": ')
    truncated = refused_by(run_beside, records)
    counts.write_bytes(b"{}\n")
    short = refused_by(run_beside, records)
    counts.unlink()
    gone = refused_by(run_beside, records)

    assert truncated == "counts.json: json_invalid"
    assert short == "counts.json: sessions: Field required"
    assert gone.startswith("records.jsonl has no counts.json beside it")
    for line in (truncated, short, gone):
        one_line_without_a_path(line, folder)


def test_a_missing_file_or_a_folder_in_its_place_is_refused_by_name_and_kind(
    tmp_path: Path,
) -> None:
    """A path that names nothing, or a folder where a file should be, is refused by the file's name and the kind on every reader, never by the path or a traceback."""

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    (folder / "runs.json").mkdir()
    (folder / "set.yaml").mkdir()
    (folder / "records.jsonl").mkdir()

    lines = [
        refused_by(lambda path: read_record(Runs, given(path)), folder / "gone.json"),
        refused_by(lambda path: read_record(Runs, given(path)), folder / "runs.json"),
        refused_by(
            lambda path: read_identified(Loop, given(path), "the loop"),
            folder / "x.json",
        ),
        refused_by(lambda path: read_set(path, QuestionSet), folder / "gone.yaml"),
        refused_by(lambda path: read_set(path, QuestionSet), folder / "set.yaml"),
        refused_by(read_records, folder / "records.jsonl"),
    ]

    assert lines[0] == "gone.json: No such file or directory"
    assert lines[1] == "runs.json: Is a directory"
    assert lines[2] == "x.json: No such file or directory"
    assert lines[3].startswith("gone.yaml: ")
    assert lines[4].startswith("set.yaml: ")
    assert lines[5].startswith("records.jsonl: ")
    for line in lines:
        one_line_without_a_path(line, folder)


def test_an_os_error_on_one_line_is_its_place_and_the_errnos_kind_never_its_path_or_words() -> (
    None
):
    """one_line once said an OS error by the basename of the path it names, one the command resolved, and by its strerror, a library's words: the errno's kind now, under the place a placed_at block gave it, and the class alone when it carries no errno."""

    planted = OSError(errno.EACCES, "planted words", "planted path")

    assert one_line(planted) == "Permission denied"
    assert one_line(FileNotFoundError("planted path")) == "FileNotFoundError"

    with pytest.raises(PlacedError) as placed, placed_at("--out"):
        raise planted

    assert one_line(placed.value) == "--out: Permission denied"


def test_the_tree_ends_a_malformed_record_on_one_line_with_nothing_written(
    tmp_path: Path,
) -> None:
    """Through the command tree a loop record that is no loop, and a baseline set that is no YAML, each end the leaf on one line under its path with the file's name and the kind, the output root never made."""

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    loop = folder / "loop.json"
    loop.write_text('{"id": "a sentence a record holds"}\n', encoding="utf-8")
    baseline = folder / "set.yaml"
    baseline.write_bytes(b"find: [")
    root = folder / "root"

    with pytest.raises(SystemExit) as status:
        args = build_parser().parse_args(
            ["audit", "tune", "round", "rounds", "status", "--loop", str(loop)]
        )
        args.run(args)
    with pytest.raises(SystemExit) as locks:
        args = build_parser().parse_args(
            [
                "audit",
                "tune",
                "prepare",
                "locks",
                "--root",
                str(root),
                "--baseline",
                str(baseline),
                "--tune",
                "random=a.json",
                "keyword=b.json",
            ]
        )
        args.run(args)

    assert str(status.value).startswith(
        "audit tune round rounds status: loop.json: id: String should match pattern"
    )
    assert str(locks.value).startswith("audit tune prepare locks: set.yaml: YAML: ")
    for line in (str(status.value), str(locks.value)):
        one_line_without_a_path(line, folder)
    assert not root.exists()


def lines_of(folder: Path, readers: list[tuple[Reader, Path]]) -> list[str]:
    """Each reader's one refusal line over its path, every line one without a path."""

    lines = [refused_by(reader, path) for reader, path in readers]
    for line in lines:
        one_line_without_a_path(line, folder)

    return lines


def test_the_other_readers_refuse_by_the_files_name_the_line_and_a_fixed_kind(
    tmp_path: Path,
) -> None:
    """The units file, the sealed units file, the known-pairs index, a template, a record given as a folder, a wrong-suffix question set and a stray .json beside the sets.

    Each over an absolute path, each one line by the file's name, the line when there is one,
    and the kind, nothing of the file's text.
    """

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    (folder / "units.jsonl").write_bytes(b'{"session": "s", \n')
    (folder / "sealed.jsonl").write_bytes(b"[1]\n")
    (folder / "known.tsv").write_bytes(
        b"session\tturn_idx\tturn_uuid8\n11111111\ta sentence /home/example\t\n"
    )
    (folder / "bytes.tsv").write_bytes(b"\xff\xfe")
    (folder / "templates.yaml").write_text(
        "proposer: |\n  # Round $round\n\n  $a_sentence_in_a_file\n"
        "trimmer: '# Round $round'\nmerger: '# Round $round'\n",
        encoding="utf-8",
    )
    (folder / "runs.json").mkdir()
    (folder / "set.json").write_text("{}\n", encoding="utf-8")

    lines = lines_of(
        folder,
        [
            (read_units, folder / "units.jsonl"),
            (lambda path: sessions_of(given(path)), folder / "sealed.jsonl"),
            (read_known, folder / "known.tsv"),
            (read_known, folder / "bytes.tsv"),
            (
                lambda path: pins_of(given(path), pinned_at="x"),
                folder / "templates.yaml",
            ),
            (lambda path: read_record(Runs, record_file(path)), folder / "runs.json"),
            (lambda path: read_question_set(given(path)), folder / "set.json"),
        ],
    )

    assert lines == [
        "units.jsonl:1: json_invalid",
        "sealed.jsonl:1: no JSON object with a session id",
        "known.tsv:2: turn_idx is not an integer",
        "bytes.tsv: not UTF-8 text",
        "templates.yaml: proposer:3: names a field the generator does not fill",
        "runs.json: Is a directory",
        "set.json: a question set file is .yaml, the library's format",
    ]


def test_a_validation_failure_renders_by_position_with_fixed_words_and_nothing_of_the_document(
    tmp_path: Path,
) -> None:
    """A stored validation whose check names hold a newline and a path, and a loop whose root is no absolute path, are each refused on one line of the renderer's own words: the place by position, the rule's sentence, no text of the file."""

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    loop = loop_stub(truths_of(8), folder=folder)
    validation = folder / "validation.json"
    validation.write_text(
        json.dumps(
            {
                "loop": loop.id,
                "round": 1,
                "section": "find",
                "written_at": "2026-01-01T00:00:00+00:00",
                "candidate": loop.baseline.model_dump(),
                "baseline": loop.baseline.model_dump(),
                "bundle": {"path": "bundle.json", "sha256": "ab" * 32},
                "error_table": {"path": "error_table.json", "sha256": "ab" * 32},
                "checks": [
                    {
                        "name": "a sentence\nover two lines /home/example/path",
                        "holds": True,
                        "detail": "x",
                    }
                ],
                "valid": True,
            }
        ),
        encoding="utf-8",
    )
    rootless = loop.model_dump(mode="json")
    rootless.update(
        root="relative/root",
        rounds_path="relative/root/rounds.jsonl",
        lock_path="relative/root/lock.json",
        replay_path="relative/root/replay.json",
    )
    rootless["round0"]["path"] = "relative/root/round0.json"
    rootless["locks"]["path"] = "relative/root/locks.json"
    rootless["id"] = identity_of_document(rootless)
    (folder / "loop.json").write_text(json.dumps(rootless), encoding="utf-8")

    checks, root = lines_of(
        folder,
        [
            (lambda path: read_record(Validation, given(path)), validation),
            (
                lambda path: read_identified(Loop, given(path), "the loop"),
                folder / "loop.json",
            ),
        ],
    )

    assert checks == (
        "validation.json: checks.0.name: Input should be 'canonical leaves active', "
        "'auxiliary texts kept' or 'changed places tagged'"
    )
    assert root.startswith("loop.json: ")
    assert root.endswith("root: is not an absolute resolved path")
    assert "relative" not in root


def test_a_truncated_pinned_record_is_refused_by_its_name_before_and_at_the_reader(
    tmp_path: Path,
) -> None:
    """A truncated locks.json or round0.json fails the loop's pin check by the file's name; a truncated selection.json ends the round's append, and a truncated gate.json its reader, each by the file's name and the kind, never by a path."""

    root = tmp_path / "work"
    built, loop_root, loop = round_zero(FUNCTIONS, root)
    selftest(FUNCTIONS, loop, built)
    lines = []
    for name in ("locks.json", "round0.json"):
        whole = (loop_root / name).read_bytes()
        (loop_root / name).write_bytes(whole[: len(whole) // 2])
        lines.append(refused_by(lambda path: read_loop(given(path)), loop))
        (loop_root / name).write_bytes(whole)
    selection = loop_root / "rounds" / "1" / "find" / "selection.json"
    selection.parent.mkdir(parents=True)
    selection.write_bytes(b'{"loop": "')
    with pytest.raises(SystemExit) as appended:
        args = build_parser().parse_args(
            ["audit", "tune", "round", "rounds", "append", "--loop", str(loop)]
        )
        args.run(args)
    gate = selection.with_name("gate.json")
    gate.write_bytes(b'{"loop": "')
    lines.append(refused_by(lambda path: read_record(GateVerdict, given(path)), gate))

    assert lines[0] == "loop.json: the locks record has moved from the pinned sha256"
    assert lines[1] == "loop.json: Round 0 has moved from the pinned sha256"
    assert str(appended.value) == (
        "audit tune round rounds append: selection.json: json_invalid"
    )
    assert lines[2] == "gate.json: json_invalid"
    for line in [*lines, str(appended.value)]:
        one_line_without_a_path(line, root)


def test_a_bundle_short_of_the_error_tables_entry_is_refused_by_position_before_validate_reads_it(
    tmp_path: Path,
) -> None:
    """A bundle.json whose files list lacks the error table's entry, or a brief's, is refused by the record at its reader, and validate ends on that line with no attempt written."""

    root = tmp_path / "work"
    built, loop_root, loop = round_zero(FUNCTIONS, root)
    out = root / "out"
    out.mkdir()
    selftest(FUNCTIONS, loop, built)
    brief(FUNCTIONS, loop, built, out, "baseline")
    bundle = loop_root / "rounds" / "1" / "bundle" / "bundle.json"
    loaded = loaded_json(bundle.read_bytes())
    assert isinstance(loaded, dict)
    document: dict[str, object] = loaded
    entries = document["files"]
    assert isinstance(entries, list)
    tags = root / "tags.json"
    tags.write_text(json.dumps({"clauses": {}}), encoding="utf-8")

    def refusing(files: list[dict[str, object]]) -> str:
        bundle.write_text(json.dumps({**document, "files": files}), encoding="utf-8")
        with pytest.raises(ValueError) as refusal:
            commands.validate(
                loop=loop,
                baseline=built["sets"]["baseline"][0],
                candidate=built["sets"]["better"][0],
                tags=tags,
            )
        return str(refusal.value)

    without_table = refusing(
        [entry for entry in entries if entry["path"] != "error_table.json"]
    )
    without_brief = refusing(
        [entry for entry in entries if entry["path"] != "find/merger.md"]
    )

    assert without_table == (
        "validate: bundle.json: files: lists no entry for the error table"
    )
    assert without_brief == (
        "validate: bundle.json: files: lists no entry for a brief of the section"
    )
    assert not (loop_root / "rounds" / "1" / "find" / "validations").exists()
    with pytest.raises(ValueError, match="lists no entry for the error table"):
        Bundle.model_validate({**document, "files": []})


def test_a_units_file_named_by_a_runs_record_and_a_wrong_suffix_baseline_are_refused_by_name_through_locks(
    tmp_path: Path,
) -> None:
    """Through prepare locks, a baseline that is no .yaml file and a Runs record whose units file is gone each end the leaf on one line by the file's name and the kind, the root never made."""

    root = tmp_path / "work"
    built = world(root)
    loop_root = root / "loop"
    baseline = root / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    moved = built["runs"]["baseline"]["random"].with_name("moved.json")
    moved.write_text(
        json.dumps({"units": "gone-units.jsonl", "records": {"find": ["r.jsonl"]}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as suffix:
        commands.locks(
            root=loop_root,
            baseline=baseline,
            tune=[f"random={moved}", f"keyword={built['runs']['baseline']['keyword']}"],
        )
    with pytest.raises(ValueError) as units:
        commands.locks(
            root=loop_root,
            baseline=built["sets"]["baseline"][0],
            tune=[f"random={moved}", f"keyword={built['runs']['baseline']['keyword']}"],
        )

    assert str(suffix.value) == (
        "locks: baseline.json: a question set file is .yaml, the library's format"
    )
    assert (
        str(units.value)
        == "locks: moved.json: units: names a units file that is not there"
    )
    for line in (str(suffix.value), str(units.value)):
        one_line_without_a_path(line, root)
    assert not loop_root.exists()


def test_the_locks_refuse_a_shadow_runs_record_by_its_name_and_a_shared_units_file_by_the_kind(
    tmp_path: Path,
) -> None:
    """Through prepare locks over absolute paths, a shadow model's Runs record naming a units file that is gone or of another hash, and two splits on one units file, each end the leaf on one line by the record's name or the kind, the root never made."""

    root = tmp_path / "work"
    built = world(root)
    loop_root = root / "loop"
    haiku = built["shadows"]["haiku"]
    document = loaded_json(haiku["random"].read_bytes())
    assert isinstance(document, dict)
    gone = haiku["random"].with_name("gone.json")
    gone.write_text(
        json.dumps({**document, "units": "gone-units.jsonl"}), encoding="utf-8"
    )
    other = haiku["random"].with_name("other.json")
    other.write_text(
        json.dumps({**document, "units": str(built["units"]["keyword"])}),
        encoding="utf-8",
    )
    baseline = built["runs"]["baseline"]

    def refusing(tune: list[str], shadow: list[list[str]]) -> str:
        with pytest.raises(ValueError) as refusal:
            commands.locks(
                root=loop_root,
                baseline=built["sets"]["baseline"][0],
                tune=tune,
                shadow=shadow,
            )
        return str(refusal.value)

    lines = [
        refusing(
            pair(baseline), [["haiku", f"random={gone}", f"keyword={haiku['keyword']}"]]
        ),
        refusing(
            pair(baseline),
            [["haiku", f"random={other}", f"keyword={haiku['keyword']}"]],
        ),
        refusing(
            [f"random={baseline['random']}", f"keyword={baseline['random']}"],
            shadow_pairs(built),
        ),
    ]

    assert lines == [
        "locks: gone.json: units: No such file or directory",
        "locks: other.json: names a units file of another hash",
        "locks: two splits share a units file",
    ]
    for line in lines:
        one_line_without_a_path(line, root)
    assert not loop_root.exists()


def test_brief_refuses_a_candidate_that_is_not_the_incumbent_by_the_records_name_alone(
    tmp_path: Path,
) -> None:
    """A Candidate record of the wrong set ends brief on one line naming the record file and the kind, nothing of either set's name.

    One whose name holds a newline and a path is refused at the contract first, by the field and
    the kind, the planted text in neither line; no bundle folder is made.
    """

    root = tmp_path / "work"
    built, loop_root, loop = round_zero(FUNCTIONS, root)
    selftest(FUNCTIONS, loop, built)
    salt = root / "salt.txt"
    salt.write_text("example-salt\n", encoding="utf-8")
    planted = "wrong\n/a-folder-the-line-never-names/set.yaml"
    record = loaded_json(built["candidates"]["better"].read_bytes())
    assert isinstance(record, dict)
    wrong = root / "wrong.json"
    wrong.write_text(json.dumps({**record, "name": planted}), encoding="utf-8")

    with pytest.raises(ValueError) as other:
        commands.brief(
            loop=loop,
            incumbent=built["candidates"]["better"],
            salt_file=salt,
            questions=QUESTIONS_FILE,
        )
    with pytest.raises(ValueError) as refused:
        commands.brief(
            loop=loop, incumbent=wrong, salt_file=salt, questions=QUESTIONS_FILE
        )

    assert str(other.value) == "brief: better.json: is not the log's incumbent"
    assert str(refused.value).startswith(
        "brief: wrong.json: name: String should match pattern"
    )
    for line in (str(other.value), str(refused.value)):
        one_line_without_a_path(line, root)
        assert "wrong\n" not in line and "baseline" not in line
    assert not (loop_root / "rounds").exists()


def test_validate_names_a_bad_tag_by_its_positions_and_stores_none_of_the_tags_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tag naming a session the bundle did not issue, and a clause the bundle did not propose, the clause holding a newline and a path.

    The report and the stored record say the clause and the tag by position, nothing of the Tags
    record's text; a session holding a newline and a path is refused at the contract, by position
    and the kind, no attempt written.
    """

    root = tmp_path / "work"
    built, loop_root, loop = round_zero(FUNCTIONS, root)
    out = root / "out"
    out.mkdir()
    selftest(FUNCTIONS, loop, built)
    brief(FUNCTIONS, loop, built, out, "baseline")
    table = loaded_json(
        (loop_root / "rounds" / "1" / "bundle" / "error_table.json").read_bytes()
    )
    assert isinstance(table, dict)
    issued = {stratum: table["issued"][stratum][0] for stratum in ("random", "keyword")}
    place = "find.questions.too_long"
    planted_session = "s\n/a-folder-the-line-never-names/session"
    planted_clause = "find.questions.planted\n/a-folder-the-line-never-names"
    tags = root / "tags-planted.json"
    tags.write_text(
        json.dumps(
            {"clauses": {place: [{"session": planted_session, "stratum": "random"}]}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as refused:
        commands.validate(
            loop=loop,
            baseline=built["sets"]["baseline"][0],
            candidate=built["sets"]["better"][0],
            tags=tags,
        )
    shapes = {
        "unissued": {
            place: [
                {"session": ("0123456789ab" * 6)[:64], "stratum": "random"},
                {"session": issued["keyword"], "stratum": "keyword"},
            ]
        },
        "unproposed": {
            place: [
                {"session": issued["random"], "stratum": "random"},
                {"session": issued["keyword"], "stratum": "keyword"},
            ],
            planted_clause: [{"session": issued["random"], "stratum": "random"}],
        },
    }
    details = {}
    capsys.readouterr()
    for name, clauses in shapes.items():
        tags = root / f"tags-{name}.json"
        tags.write_text(json.dumps({"clauses": clauses}), encoding="utf-8")
        commands.validate(
            loop=loop,
            baseline=built["sets"]["baseline"][0],
            candidate=built["sets"]["better"][0],
            tags=tags,
        )
        details[name] = capsys.readouterr().out

    attempts = sorted((loop_root / "rounds" / "1" / FIND / "validations").iterdir())
    stored = [read_record(Validation, given(attempt)).checks[2] for attempt in attempts]

    assert str(refused.value) == (
        "validate: tags-planted.json: clauses key 1 of 1, 0.session: String should match "
        "pattern '^[0-9a-f]{64}$'"
    )
    assert details["unissued"].splitlines()[2:6] == [
        "changed places tagged: FAILS",
        "  clause 1, tag 1: a session the bundle did not issue",
        "  clause 1: fewer distinct sessions in error than the floor",
        "  clause 1: fewer from Tune_random than the floor",
    ]
    assert details["unproposed"].splitlines()[2:4] == [
        "changed places tagged: FAILS",
        "  clause 2: a clause the bundle did not propose",
    ]
    assert len(stored) == 2
    assert [problem_words(stored[0], problem) for problem in stored[0].problems] == [
        "clause 1, tag 1: a session the bundle did not issue",
        "clause 1: fewer distinct sessions in error than the floor",
        "clause 1: fewer from Tune_random than the floor",
    ]
    assert [problem_words(stored[1], problem) for problem in stored[1].problems] == [
        "clause 2: a clause the bundle did not propose"
    ]
    for text in (
        str(refused.value),
        *details.values(),
        *(attempt.read_text("utf-8") for attempt in attempts),
    ):
        assert "a-folder-the-line-never-names" not in text
        assert "planted" not in text or text is str(refused.value)
        assert place not in text or text in details.values()


def test_a_log_changed_under_the_lock_is_refused_by_its_name_at_every_later_leaf(
    tmp_path: Path,
) -> None:
    """A blank line appended to the rounds log after the lock ends rounds status on one line naming the log by its name and the kind, never its folder."""

    _built, loop_root, loop = frozen_and_locked(tmp_path / "work")
    rounds = loop_root / "rounds.jsonl"
    rounds.write_bytes(rounds.read_bytes() + b"\n")

    with pytest.raises(ValueError) as refusal:
        commands.rounds_status(loop=loop)

    assert (
        str(refusal.value) == "rounds status: rounds.jsonl: has changed since the lock"
    )
    one_line_without_a_path(str(refusal.value), tmp_path)

"""Each command's read of a file it resumes from, on a planted malformed record at an absolute path: one line by the file's name, the line and the kind, never the folder or a value, and nothing written.

The audit run's records.jsonl, the audit report's records.jsonl, the root draft's records file,
and grade's answers.jsonl: every one read, decoded and validated whole before the command writes
anything, and refused through the contracts' position renderer, so a key the file wrote is said
by its place among its mapping's keys, counted over the line as written, and its value never; an
endpoint field outside the group's shape, a URL or a key planted there, is refused the same way
before any resume guard could print it.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.audit import DATA as AUDIT_DATA
from helpers.audit import EXPECTED_LINES, LOGS, QUESTIONS_FILE
from helpers.code import CODE
from helpers.contracts import place_among
from helpers.endpoint import AUDIT_ARGV, BASE_URL
from helpers.graders import BASE, GUIDE, grade_argv, profile_file, ran
from helpers.root_draft import FORBIDDEN_SCRIPTS, MODELS_ARGV
from helpers.root_draft import LOG_A as DRAFT_LOG_A
from helpers.root_draft import LOG_B as DRAFT_LOG_B
from helpers.root_draft import options as draft_options

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.votes import KEY_SCHEME
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.workers import PACKAGE

# A key and a value planted in a record, which no refusal may carry: the key is said by its place.
PLANTED_KEY = "planted_key"
PLANTED_VALUE = "the route said: the password is hunter2"

# The name a symlinked --out resolves to, which no line may carry: the operator typed the link's name alone.
TARGET = "planted-target.jsonl"


def planted(line: str, under: str | None = None) -> str:
    """The JSON line with the planted key and value added, at its top level or under the key `under`."""

    record = json.loads(line)
    target = record if under is None else record[under]
    target[PLANTED_KEY] = PLANTED_VALUE

    return json.dumps(record) + "\n"


def refusal_of(argv: list[str]) -> str:
    """The command's refusal of its line: the SystemExit's message, which the command prints as its one stderr line."""

    with pytest.raises(SystemExit) as exited:
        args = build_parser().parse_args(argv)
        args.run(args)

    return str(exited.value)


def clean(message: str, folder: Path) -> bool:
    """Whether the message is one line that names neither the folder nor the planted key or value."""

    return (
        "\n" not in message
        and str(folder) not in message
        and PLANTED_KEY not in message
        and PLANTED_VALUE not in message
    )


def draft_line(out: Path) -> list[str]:
    """A root draft dry run over the hand-written logs into `out`, under the settings the draft helper's options run with, so the report beside the records matches."""

    return [
        "root",
        "draft",
        str(DRAFT_LOG_A),
        str(DRAFT_LOG_B),
        "--out",
        str(out),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
        "--candidates",
        "2",
        "--workers",
        "1",
        "--window",
        "1",
        "--tokenizer",
        "words",
        "--dry-run",
    ]


def test_the_audit_run_refuses_a_malformed_records_line_by_the_files_name_and_writes_nothing(
    tmp_path: Path,
) -> None:
    """A records.jsonl under --out with a line outside its contract is refused before the walk, the mkdir and counts.json: one line naming the file, the line and the planted key by its place, and --out holds what it held."""

    out = tmp_path / "out"
    out.mkdir()
    good = EXPECTED_LINES[0].replace("<root>", str(PACKAGE))
    records = out / "records.jsonl"
    records.write_text(good + planted(good, "find"), encoding="utf-8")
    before = records.read_bytes()

    message = refusal_of(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
        ]
    )

    assert message == (
        f"audit run: records.jsonl:2: find: {place_among(json.loads(good)['find'], PLANTED_KEY)}: Extra inputs are not permitted"
    )
    assert clean(message, tmp_path)
    assert sorted(path.name for path in out.iterdir()) == ["records.jsonl"]
    assert records.read_bytes() == before


@pytest.mark.parametrize(
    "field",
    [f"{BASE_URL}?key={PLANTED_VALUE}", PLANTED_VALUE],
    ids=["a URL in the endpoint field", "a key in the endpoint field"],
)
def test_an_endpoint_field_outside_the_groups_shape_is_refused_by_place_before_the_resume_guard_prints_it(
    field: str, tmp_path: Path
) -> None:
    """The resume guard says `was written under --model NAME:model` with the record's own endpoint field, so a malformed record holding a URL or a key there would print it.

    The contract holds the field to the group's shape, so the line is refused by place first and
    the value stays off stderr.
    """

    out = tmp_path / "out"
    out.mkdir()
    record = json.loads(EXPECTED_LINES[0].replace("<root>", str(PACKAGE)))
    record["find"]["endpoint"] = field
    (out / "records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    message = refusal_of(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
        ]
    )

    assert message == (
        "audit run: records.jsonl:1: find.endpoint: String should match "
        "pattern '^[A-Za-z_][A-Za-z0-9_]{0,31}$'"
    )
    assert clean(message, tmp_path)
    assert BASE_URL not in message
    assert sorted(path.name for path in out.iterdir()) == ["records.jsonl"]


def test_the_audit_report_refuses_a_malformed_records_line_by_the_files_name_and_writes_no_report(
    tmp_path: Path,
) -> None:
    """A records.jsonl with a line outside its contract is refused before the report is computed or written: one line naming the file, the line and the planted key by its place, and no report.json."""

    good = EXPECTED_LINES[0].replace("<root>", str(PACKAGE))
    records = tmp_path / "records.jsonl"
    records.write_text(good + planted(good, "find"), encoding="utf-8")
    shutil.copyfile(AUDIT_DATA / "counts.json", tmp_path / "counts.json")
    report = tmp_path / "report.json"

    message = refusal_of(
        [
            "audit",
            "report",
            "--questions",
            str(QUESTIONS_FILE),
            str(records),
            "--units",
            str(AUDIT_DATA / "units.jsonl"),
            "--out",
            str(report),
        ]
    )

    assert message == (
        f"audit report: records.jsonl:2: find: {place_among(json.loads(good)['find'], PLANTED_KEY)}: Extra inputs are not permitted"
    )
    assert clean(message, tmp_path)
    assert not report.exists()


def test_the_root_draft_refuses_a_malformed_records_line_by_the_files_name_and_leaves_the_report_as_it_was(
    tmp_path: Path,
) -> None:
    """A records file with a line outside the writer's contract, under a report that matches the run, is refused before any walk or call: one line naming the file, the line and the planted key by its place, and the report beside it keeps its bytes."""

    out = tmp_path / "records.jsonl"
    draft(draft_options(out))
    first = out.read_text(encoding="utf-8").splitlines()[0]
    with out.open("a", encoding="utf-8") as file:
        file.write(planted(first))
    report_before = report_path(out).read_bytes()

    message = refusal_of(draft_line(out))

    assert message == (
        f"root draft: records.jsonl: line 3: {place_among(json.loads(first), PLANTED_KEY)}: Extra inputs are not permitted"
    )
    assert clean(message, tmp_path)
    assert report_path(out).read_bytes() == report_before


def test_the_root_draft_resumes_past_a_record_without_a_trajectory_as_a_haystack_line(
    tmp_path: Path,
) -> None:
    """A valid record without a trajectory, a haystack session as root build takes one, once crashed the resume on its drafters and was then refused by position.

    Under the plain logs input every line of the file is the run's one source, --source as given,
    which the resume holds each record to before it counts it, so the haystack line here carries
    the first record's source block. The picks input writes such lines, so the resume reads one as a haystack line done by its
    hash: the rerun selects nothing, calls no worker, and leaves the file as it was.
    """

    out = tmp_path / "records.jsonl"
    draft(draft_options(out))
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    haystack = json.loads(
        (PACKAGE / "tests" / "data" / "root-build" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[1]
    )
    assert haystack.get("trajectory") is None
    # The line stands under this run's tier facts, whose drafting record every line is held to.
    haystack["tier"] = first["tier"]
    haystack["source"] = first["source"]
    with out.open("a", encoding="utf-8") as file:
        file.write(json.dumps(haystack) + "\n")
    written = out.read_bytes()

    report = draft(draft_options(out, scripts=FORBIDDEN_SCRIPTS))

    assert (report.sessions, report.done, report.selected, report.kept) == (
        2,
        2,
        [],
        [],
    )
    assert out.read_bytes() == written


def test_grade_refuses_a_second_header_by_the_files_name_before_any_render_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A header among the answers was found after the renders, leaving renders/ under --out.

    The header's place is held when the store is opened, before the part file, the renders and
    any paid call: exit 1 with one line naming the file and the line, and --out holds the store
    alone.
    """

    out = tmp_path / "out"
    out.mkdir()
    header = {
        "kind": "header",
        "key_scheme": KEY_SCHEME,
        "reply": "0" * 64,
        "baseline": None,
        "profile_hash": "0" * 64,
        "modality": "image",
        "settings_hash": "0" * 64,
        "questions_sha256": "0" * 64,
        "prompts_sha256": "0" * 64,
        "code": CODE.model_dump(),
    }
    store = out / "answers.jsonl"
    store.write_text(
        json.dumps(header) + "\n" + json.dumps(header) + "\n", encoding="utf-8"
    )
    before = store.read_bytes()
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert code == 1
    assert err.splitlines()[-1] == "grade: answers.jsonl: line 2 is a second header"
    assert clean(err.splitlines()[-1], tmp_path)
    assert sorted(path.name for path in out.iterdir()) == ["answers.jsonl"]
    assert store.read_bytes() == before


@pytest.mark.parametrize(
    ("damage", "expected"),
    [
        (
            lambda answer: {**answer, "classification": {PLANTED_KEY: PLANTED_VALUE}},
            "line 2: answer.classification.requested_model: Field required",
        ),
        (
            lambda answer: {**answer, "endpoint": f"{BASE_URL}?key={PLANTED_VALUE}"},
            (
                "line 2: answer.endpoint: String should match pattern "
                "'^[A-Za-z_][A-Za-z0-9_]{0,31}$'"
            ),
        ),
    ],
    ids=["an answer outside its shape", "a URL in the answer's endpoint field"],
)
def test_grade_refuses_a_malformed_answer_under_its_own_header_by_the_files_name_and_publishes_nothing(
    damage: Callable[[dict[str, object]], dict[str, object]],
    expected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rerun's own store with an answer outside its shape, or with a URL where the group's name goes, is refused once the header matches, before any paid call.

    Exit 1 with one line naming the file, the line and the first problem's place, never the
    value, and no votes published.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    first, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)
    out = tmp_path / "out"
    store = out / "answers.jsonl"
    header, answer, *rest = store.read_text(encoding="utf-8").splitlines()
    damaged = json.dumps(damage(json.loads(answer)))
    store.write_text("\n".join([header, damaged, *rest]) + "\n", encoding="utf-8")
    (out / "votes.jsonl").unlink()
    before = store.read_bytes()

    second, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (first, second) == (0, 1)
    assert err.splitlines()[-1] == f"grade: answers.jsonl: {expected}"
    assert clean(err.splitlines()[-1], tmp_path)
    assert BASE_URL not in err
    assert not (out / "votes.jsonl").exists()
    assert not (out / "votes.jsonl.part").exists()
    assert store.read_bytes() == before


def test_the_root_draft_names_a_symlinked_out_as_typed_never_by_its_target(
    tmp_path: Path,
) -> None:
    """The resume refusals named the records file by the basename of its resolved path, so a --out that is a link printed the target's name, which the operator never typed: the resolved form of an argument is the leak, its basename included.

    The file is named as given, the target's name reaches no line, and the report beside the
    target keeps its bytes.
    """

    target = tmp_path / TARGET
    draft(draft_options(target))
    first = target.read_text(encoding="utf-8").splitlines()[0]
    with target.open("a", encoding="utf-8") as file:
        file.write(planted(first))
    link = tmp_path / "records.jsonl"
    link.symlink_to(TARGET)
    report_before = report_path(target).read_bytes()

    message = refusal_of(draft_line(link))

    assert message == (
        f"root draft: records.jsonl: line 3: {place_among(json.loads(first), PLANTED_KEY)}: Extra inputs are not permitted"
    )
    assert TARGET.removesuffix(".jsonl") not in message
    assert clean(message, tmp_path)
    assert report_path(target).read_bytes() == report_before


def test_the_root_draft_refuses_an_out_that_is_a_link_to_a_report_file_by_the_flag_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The --out guard once read the suffix off the name as given alone, so a link named records.jsonl at a .report.json file passed the parse, and the report write after it printed the target's stem through the OS error's path.

    The name given and the file the link reaches are both held to the suffix, and the refusal
    is the flag and fixed words, a usage error before any read: the target's name is in no line.
    """

    target = tmp_path / "planted-target.report.json"
    target.write_text("{}\n", encoding="utf-8")
    link = tmp_path / "records.jsonl"
    link.symlink_to(target.name)

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(draft_line(link))

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert "--out: names a report file" in err
    assert "planted-target" not in err
    assert str(tmp_path) not in err


def refusing_reads(monkeypatch: pytest.MonkeyPatch, refused: Path) -> None:
    """Path.read_bytes with the system refusing `refused`, as a file without read permission is refused, the path it was opened under as the error's filename, so the pin holds where the test runs as root; every other read is the real one."""

    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self.name == refused.name:
            raise PermissionError(13, "Permission denied", str(self))

        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


@pytest.mark.parametrize(
    ("kind", "folder"),
    [("Is a directory", True), ("Permission denied", False)],
    ids=["a folder at the report", "a report the system refuses to read"],
)
def test_the_root_draft_says_a_report_it_cannot_read_by_the_records_file_as_typed_and_the_kind(
    kind: str, folder: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report beside a records file reached through a link, which the system refuses to read, a folder where the report sits or a file it may not read: the line once carried the basename of the error's own path, the target's, through os_words.

    The line is the report's role beside the records file as typed and the error's kind: the
    target's name and the folder reach no line.
    """

    target = tmp_path / TARGET
    target.write_bytes(b"")
    report = report_path(target)
    if folder:
        report.mkdir()
    else:
        report.write_bytes(b"{}\n")
        refusing_reads(monkeypatch, report)
    link = tmp_path / "records.jsonl"
    link.symlink_to(TARGET)

    message = refusal_of(draft_line(link))

    assert message == f"root draft: the report beside records.jsonl: {kind}"
    assert TARGET.removesuffix(".jsonl") not in message
    assert clean(message, tmp_path)

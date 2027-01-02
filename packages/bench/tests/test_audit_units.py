"""The audit held to a units file, over the hand-written logs under tests/data/audit with the stand-in workers, and the records file a run may extend: one questions file per records file."""

import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from helpers.audit import (
    DATA,
    EXPECTED_LINES,
    EXPECTED_RECORDS,
    FORBIDDEN_CLASSIFY,
    HELD,
    LOGS,
    QUESTIONS,
    QUESTIONS_FILE,
    SESSION_ONE,
    SESSION_THREE,
    StillClock,
    options,
    records_text,
)
from helpers.classify import stand_in
from helpers.endpoint import AUDIT_ARGV

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import (
    ListedUnits,
    Plan,
    RefusedLog,
)
from thirdviewbench.contracts.calibration import QuestionReport
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
)
from thirdviewbench.contracts.sessions import READER_RULE
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.questions import names_of
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import SetRun, report_of, run_beside, table_of
from thirdviewbench.data.audit.run import Workers, audit, plan, plan_line
from thirdviewbench.data.audit.walk.units import LOG_REFUSED, TURN_MISSING, read_units

# The tests' set's names, which the table prints a stored question or class by.
NAMES = names_of(QUESTIONS.texts)

# The units file over the hand-written logs: one turn of each session.
UNITS = DATA / "units.jsonl"

# Two units for the refusal cases beside HELD: one whose session no log holds, one whose uuid is another session's.
OUTSIDE = {"session": SESSION_THREE, "uuid": "0c0c0003-0000-4000-8000-000000000000"}
ELSEWHERE = {"session": SESSION_ONE, "uuid": "0b0b0003-0000-4000-8000-000000000000"}
OUTSIDE_REASON = (
    f"unit {SESSION_THREE} {OUTSIDE['uuid']}: the session is not under the paths"
)
ELSEWHERE_REASON = (
    f"unit {SESSION_ONE} {ELSEWHERE['uuid']}: the uuid is not in the session"
)

# The human turns of HELD's session over the hand-written logs, the plan's turns once that session is selected; the agent log's sidechain turns are none of them.
HELD_SESSION_TURNS = 5

# The set every run here asks under, and a questions file no run asks under, for the records aged in the other-file test, with the refusal it meets.
PRODUCTION = QUESTIONS
OLD_FILE = "dd" * 32
AGED_FILE_REASON = r"records\.jsonl:\d+: written under another questions file or prompts file: a new --out"

# The questions file field as the records write it and as the aged records write it.
CURRENT_VERSION = f'"questions_sha256":"{PRODUCTION.sha256}"'
AGED_VERSION = f'"questions_sha256":"{OLD_FILE}"'


def test_a_run_under_units_covers_the_listed_turns_alone_and_resumes_by_uuid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--units must hold the run to the listed turns: one classify request per unit, their records alone, the plan's calls one per unit, and the file's hash and count in counts.json.

    A rerun under a longer list audits the new turn alone. The requests are counted at the worker
    seam, since the stand-ins leave nothing per request behind, so a run that rendered every turn
    and classified the listed ones would show there where the records alone would pass it. The
    third session has two eligible turns and no listed unit, so the plan counts it done and a
    selection that fell open for an unlisted session would send its turns and show in every
    count. The command line's dry run under --units plans the same two units, so the flag reaches
    the run, and a log the sessions worker refuses is said and listed once, so the run walks once.
    """

    sent: dict[str, int] = {}

    def counted(
        posting: Posting,
        texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        window: int,
    ) -> Iterator[Classification]:
        def noted() -> Iterator[ClassifyRequest]:
            for request in requests:
                sent["classify"] = sent.get("classify", 0) + 1
                yield request

        return stand_in(posting, texts, noted(), window)

    workers = Workers(classify=counted)
    out = tmp_path / "out"
    units = read_units(UNITS)

    broken = tmp_path / "broken.jsonl"
    unlisted = DATA / "failing.jsonl"
    paths = (LOGS, unlisted, broken)
    refused = RefusedLog(log=4, under=3, exit_code=1)
    listed = Plan(
        sessions=3,
        done=1,
        selected=2,
        turns=8,
        units=2,
        grown=0,
        growth=0,
        gaps=2,
        calls=2,
    )
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        *map(str, paths),
        *AUDIT_ARGV,
        "--units",
        str(UNITS),
        "--out",
        str(out),
    ]
    args = build_parser().parse_args([*argv, "--dry-run"])
    args.run(args)

    assert capsys.readouterr().out == f"{plan_line(listed)}\n"
    assert plan(replace(options(out, paths=paths), units=units)) == listed

    capsys.readouterr()
    counts = audit(replace(options(out, paths=paths, workers=workers), units=units))

    said = capsys.readouterr().err.splitlines()
    assert records_text(out) == EXPECTED_LINES[1] + EXPECTED_LINES[4]
    assert sent == {"classify": 2}
    assert (counts.calls, counts.run.units, counts.run.refused) == (
        2,
        ListedUnits(sha256=sha256(UNITS.read_bytes()).hexdigest(), count=2),
        [refused],
    )
    assert [line for line in said if line.startswith("log ")] == [
        "log 4 under path 3: the sessions worker refused, exit 1"
    ]
    assert plan(replace(options(out, paths=paths), units=units)) == Plan(
        sessions=3,
        done=3,
        selected=0,
        turns=0,
        units=0,
        grown=0,
        growth=0,
        gaps=0,
        calls=0,
    )

    longer = tmp_path / "units.jsonl"
    added = {
        "session": SESSION_ONE,
        "uuid": "0a0a0003-0000-4000-8000-000000000000",
        "label": "positive",
        "leaves": ["too_long"],
    }
    longer.write_bytes(UNITS.read_bytes() + json.dumps(added).encode() + b"\n")

    rerun = audit(
        replace(options(out, paths=paths, workers=workers), units=read_units(longer))
    )

    assert records_text(out) == "".join(EXPECTED_LINES[index] for index in (1, 4, 0))
    # Three listed units: a first request each, and the block request of the one whose overall reaches the gate.
    assert sent == {"classify": 4}
    assert rerun.run.units == ListedUnits(
        sha256=sha256(longer.read_bytes()).hexdigest(), count=3
    )


@pytest.mark.parametrize(
    ("units", "reason", "counted"),
    [
        ([OUTSIDE], OUTSIDE_REASON, (1, 0)),
        ([ELSEWHERE], ELSEWHERE_REASON, (0, 1)),
        ([HELD, OUTSIDE, ELSEWHERE], f"{OUTSIDE_REASON}\n{ELSEWHERE_REASON}", (1, 1)),
    ],
    ids=[
        "a session not under the paths",
        "a uuid in another session",
        "both, beside one held",
    ],
)
def test_a_unit_the_paths_do_not_hold_is_refused_by_a_run_and_counted_by_the_dry_run(
    units: list[dict[str, str]],
    reason: str,
    counted: tuple[int, int],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A listed unit the paths cannot cover would come out as a unit missing from the report, after every other unit's paid calls.

    The run refuses each such unit by name first, with every worker but sessions forbidden so a
    call would fail the test, and makes nothing under --out. The dry run, the report mode over a
    folder whose logs a project folder rename moved or whose sealed list names a turn the log no
    longer carries, counts each by kind instead, and plans the held unit beside them; from the command line the plan line
    carries each kind with a count and no kind without one. A log the sessions worker refused on
    the way is said by each before its own words, so the walk's words are never lost to it.
    """

    path = tmp_path / "units.jsonl"
    path.write_text(
        "".join(
            json.dumps({**unit, "label": "negative", "leaves": []}) + "\n"
            for unit in units
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    paths = (LOGS, tmp_path / "broken.jsonl")
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)
    run = replace(options(out, paths=paths, workers=forbidden), units=read_units(path))
    held = int(HELD in units)
    log_refused, turn_missing = counted

    with pytest.raises(ValueError) as run_refusal:
        audit(run)

    planned = plan(run)

    said = capsys.readouterr().err.splitlines()
    assert str(run_refusal.value) == reason
    assert planned == Plan(
        sessions=2,
        done=2 - held,
        selected=held,
        turns=HELD_SESSION_TURNS * held,
        units=held,
        grown=0,
        growth=0,
        gaps=held,
        calls=held,
        log_refused=log_refused,
        turn_missing=turn_missing,
    )
    assert [line for line in said if line.startswith("log ")] == [
        "log 3 under path 2: the sessions worker refused, exit 1"
    ] * 2
    assert not out.exists()

    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        *map(str, paths),
        "--log-format",
        "claude-code",
    ]
    args = build_parser().parse_args(
        [*argv, "--units", str(path), "--out", str(out), "--dry-run"]
    )
    args.run(args)

    line = capsys.readouterr().out
    assert line == f"{plan_line(planned)}\n"
    for kind, count in ((LOG_REFUSED, log_refused), (TURN_MISSING, turn_missing)):
        item = f", {count} listed units the paths do not hold: {kind},"
        assert (item in line) == (count > 0)
    assert line.count("the paths do not hold") == log_refused + turn_missing
    assert not out.exists()


def every_record_aged(text: str) -> str:
    """The records with every one under OLD_FILE."""

    return text.replace(CURRENT_VERSION, AGED_VERSION)


def last_record_aged(text: str) -> str:
    """The records with the last one under OLD_FILE and the first ones as written, so a check that reads the first record alone would pass it."""

    lines = text.rstrip("\n").split("\n")
    lines[-1] = lines[-1].replace(CURRENT_VERSION, AGED_VERSION)

    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "aged_by",
    [every_record_aged, last_record_aged],
    ids=[
        "every record under the other file",
        "the last record alone under it, the first current",
    ],
)
def test_a_records_file_under_another_questions_file_is_refused_and_an_empty_one_starts_fresh(
    aged_by: Callable[[str], str], tmp_path: Path
) -> None:
    """A run resumes by skipping the turns records.jsonl holds, so a run under a new QUESTION_VERSION into an old --out would skip the old version's turns and leave two versions mixed in one file.

    The run and the plan refuse the file by name with both versions before any call, read from
    every record, so one record under another version is refused. A file under the run's own
    version resumes as the limited run's rerun above does, and an empty file starts fresh as an
    absent one does.
    """

    out = tmp_path / "out"
    audit(options(out, limit=1))
    path = out / "records.jsonl"
    aged = aged_by(path.read_text(encoding="utf-8"))
    assert aged.count(f'"reader_rule":"{READER_RULE}"') == aged.count("\n")
    path.write_text(aged, encoding="utf-8")
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)

    with pytest.raises(ValueError, match=AGED_FILE_REASON):
        audit(options(out, workers=forbidden))

    with pytest.raises(ValueError, match=AGED_FILE_REASON):
        plan(options(out, workers=forbidden))

    assert path.read_text(encoding="utf-8") == aged

    path.write_text("", encoding="utf-8")
    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS


def test_a_measured_leaf_keeps_its_row_with_every_turn_answered_the_object_none_included(
    tmp_path: Path,
) -> None:
    """Under the units file, with every find call reading the object as none, the find view still rates every measured leaf over every turn: the positive unit's leaf is a miss answered at 0.1, and the negative turn's answer counts beside it.

    Under the old cliff no leaf was asked of a none, so the negative turn was out of the row and
    the leaves no unit named had no row at all.
    """

    logs = tmp_path / "logs"
    logs.mkdir()
    for log in LOGS.glob("*.jsonl"):
        (logs / log.name).write_bytes(
            log.read_bytes()
            .replace(b"[object=reply][too_long]", b"[object=none]")
            .replace(b"[too_long]", b"[object=none]")
        )
    out = tmp_path / "out"
    run = replace(
        options(out, paths=(logs,), clock=StillClock()), units=read_units(UNITS)
    )

    counts = audit(run)
    records = read_records(out / "records.jsonl")
    report = report_of(
        [
            SetRun(
                "out", 1, records, read_units(UNITS), run_beside(out / "records.jsonl")
            )
        ]
    )

    (version,) = report.versions
    rows = {question.name: question for question in version.questions}
    too_long = rows["too_long"]
    assert (counts.positives, len(records)) == (0, 2)
    assert list(rows) == [
        "pushback",
        *PRODUCTION.texts.find.leaves,
        "object",
        "fixed_after",
    ]
    assert isinstance(too_long, QuestionReport)
    assert (too_long.positives, too_long.negatives, too_long.refusals) == (1, 1, 0)
    assert [(r.recall, r.false_negatives) for r in too_long.rates] == [(0.0, 1)] * 4
    assert all(
        record.find.answers["too_long"] == 0.1 and record.find.requests == 1
        for record in records
    )
    assert re.search(
        r"^too_long\s+1\?\s+1\s+0\s+-\s+0\.5000\s",
        table_of(report, NAMES),
        re.MULTILINE,
    )

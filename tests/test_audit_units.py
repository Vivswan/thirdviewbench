"""The audit held to a units file, over the hand-written logs under tests/data/audit with the stand-in workers, and the records file a run may extend: one question version per file."""

import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from helpers.audit import (
    DATA,
    EXPECTED_LINES,
    EXPECTED_RECORDS,
    FORBIDDEN,
    HELD,
    LOGS,
    SESSION_ONE,
    SESSION_THREE,
    options,
    records_text,
)
from pydantic import BaseModel

import thirdviewbench.audit.retry as retry_module
from thirdviewbench.audit.questions import QUESTION_VERSION
from thirdviewbench.audit.run import Workers, audit, plan
from thirdviewbench.calibration.units import read_units
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import ListedUnits, Plan, RefusedLog
from thirdviewbench.contracts.sessions import READER_RULE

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

# A question version no run asks under, for the records aged in the version test, and the two refusals it meets.
OLD_VERSION = "2000-01-01.1"
AGED_FILE_REASON = (
    f"{{path}} was written under the question version {OLD_VERSION}, not "
    f"{QUESTION_VERSION}: a new question version is a new --out"
)
AGED_CALL_REASON = (
    f"record {SESSION_ONE} 0a0a0003-0000-4000-8000-000000000000 carries the "
    f"question versions {OLD_VERSION}, {QUESTION_VERSION} across its calls"
)

# The question version field as the records write it and as the aged records write it, so the reader rule, which shares the value today, stays as written.
CURRENT_VERSION = f'"question_version":"{QUESTION_VERSION}"'
AGED_VERSION = f'"question_version":"{OLD_VERSION}"'


def test_a_run_under_units_covers_the_listed_turns_alone_and_resumes_by_uuid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--units must hold the run to the listed turns: one render and three classify requests per unit, their records alone, the plan's calls units times views, and the file's hash and count in counts.json.

    A rerun under a longer list audits the new turn alone. The requests are counted at the worker
    seam, since the stand-ins leave nothing per request behind, so a run that rendered every turn
    and classified the listed ones would show there where the records alone would pass it. The
    third session has two eligible turns and no listed unit, so the plan counts it done and a
    selection that fell open for an unlisted session would send its turns and show in every
    count. The command line's dry run under --units plans the same two units, so the flag reaches
    the run, and a log the sessions worker refuses is said and listed once, so the run walks once.
    """

    sent: dict[str, int] = {}
    run = retry_module.run_worker

    def counted(
        script: Path,
        args: Sequence[str],
        requests: Iterable[BaseModel],
        record: type[BaseModel],
        window: int,
    ) -> Iterator[BaseModel]:
        def noted() -> Iterator[BaseModel]:
            for request in requests:
                sent[script.name] = sent.get(script.name, 0) + 1
                yield request

        return run(script, args, noted(), record, window)

    monkeypatch.setattr(retry_module, "run_worker", counted)
    out = tmp_path / "out"
    units = read_units(UNITS)

    broken = tmp_path / "broken.jsonl"
    unlisted = DATA / "failing.jsonl"
    paths = (LOGS, unlisted, broken)
    refused = RefusedLog(
        path="broken.jsonl", under=3, error="ENOENT: cannot read the log"
    )
    listed = Plan(sessions=3, done=1, selected=2, turns=8, units=2, calls=6)
    argv = ["audit", *map(str, paths), "--units", str(UNITS), "--out", str(out)]
    args = build_parser().parse_args([*argv, "--dry-run"])
    args.run(args)

    assert Plan.model_validate_json(capsys.readouterr().out) == listed
    assert plan(replace(options(out, paths=paths), units=units)) == listed

    capsys.readouterr()
    counts = audit(replace(options(out, paths=paths), units=units))

    said = capsys.readouterr().err.splitlines()
    assert records_text(out) == EXPECTED_LINES[1] + EXPECTED_LINES[4]
    assert sent == {"render.mts": 2, "classify.mts": 6}
    assert (counts.calls, counts.run.units, counts.run.refused) == (
        6,
        ListedUnits(sha256=sha256(UNITS.read_bytes()).hexdigest(), count=2),
        [refused],
    )
    assert [line for line in said if line.startswith("log ")] == [
        f"log broken.jsonl under path 3 refused: {refused.error}"
    ]
    assert plan(replace(options(out, paths=paths), units=units)) == Plan(
        sessions=3, done=3, selected=0, turns=0, units=0, calls=0
    )

    longer = tmp_path / "units.jsonl"
    added = {
        "session": SESSION_ONE,
        "uuid": "0a0a0003-0000-4000-8000-000000000000",
        "label": "positive",
        "leaves": ["too_long"],
    }
    longer.write_bytes(UNITS.read_bytes() + json.dumps(added).encode() + b"\n")

    rerun = audit(replace(options(out, paths=paths), units=read_units(longer)))

    assert records_text(out) == "".join(EXPECTED_LINES[index] for index in (1, 4, 0))
    assert sent == {"render.mts": 3, "classify.mts": 9}
    assert rerun.run.units == ListedUnits(
        sha256=sha256(longer.read_bytes()).hexdigest(), count=3
    )


@pytest.mark.parametrize(
    ("units", "reason"),
    [
        ([OUTSIDE], OUTSIDE_REASON),
        ([ELSEWHERE], ELSEWHERE_REASON),
        ([HELD, OUTSIDE, ELSEWHERE], f"{OUTSIDE_REASON}\n{ELSEWHERE_REASON}"),
    ],
    ids=[
        "a session not under the paths",
        "a uuid in another session",
        "both, beside one held",
    ],
)
def test_a_unit_the_paths_do_not_hold_is_refused_by_name_before_any_call(
    units: list[dict[str, str]],
    reason: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A listed unit the paths cannot cover would come out as a unit missing from the report, after every other unit's paid calls.

    The run and the plan refuse each such unit by name first, with every worker but sessions
    forbidden so a call would fail the test, and the run makes nothing under --out. A log the
    sessions worker refused on the way is said by each before its own refusal, so the walk's
    words are never lost to it.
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
    forbidden = Workers(classify=FORBIDDEN, render=FORBIDDEN)
    run = replace(options(out, paths=paths, workers=forbidden), units=read_units(path))

    with pytest.raises(ValueError) as run_refusal:
        audit(run)

    with pytest.raises(ValueError) as plan_refusal:
        plan(run)

    said = capsys.readouterr().err.splitlines()
    assert (str(run_refusal.value), str(plan_refusal.value)) == (reason, reason)
    assert [line for line in said if line.startswith("log ")] == [
        "log broken.jsonl under path 2 refused: ENOENT: cannot read the log"
    ] * 2
    assert not out.exists()


def every_call_aged(text: str) -> str:
    """The records with every call under OLD_VERSION."""

    return text.replace(CURRENT_VERSION, AGED_VERSION)


def last_call_aged(text: str) -> str:
    """The records with each one's last call, the third view, under OLD_VERSION and the others as written."""

    return "\n".join(
        AGED_VERSION.join(line.rsplit(CURRENT_VERSION, 1)) for line in text.split("\n")
    )


def last_record_aged(text: str) -> str:
    """The records with the last one's every call under OLD_VERSION and the first ones as written, so a check that reads the first record alone would pass it."""

    lines = text.rstrip("\n").split("\n")
    lines[-1] = lines[-1].replace(CURRENT_VERSION, AGED_VERSION)

    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("aged_by", "reason"),
    [
        (every_call_aged, AGED_FILE_REASON),
        (last_call_aged, AGED_CALL_REASON),
        (last_record_aged, AGED_FILE_REASON),
    ],
    ids=[
        "every call under the old version",
        "the third view alone under it",
        "the last record alone under it, the first current",
    ],
)
def test_a_records_file_under_another_question_version_is_refused_and_an_empty_one_starts_fresh(
    aged_by: Callable[[str], str], reason: str, tmp_path: Path
) -> None:
    """A run resumes by skipping the turns records.jsonl holds, so a run under a new QUESTION_VERSION into an old --out would skip the old version's turns and leave two versions mixed in one file.

    The run and the plan refuse the file by name with both versions before any call, read from
    every call of each record, so one call under another version is refused by its record. A file
    under the run's own version resumes as the limited run's rerun above does, and an empty file
    starts fresh as an absent one does.
    """

    out = tmp_path / "out"
    audit(options(out, limit=1))
    path = out / "records.jsonl"
    aged = aged_by(path.read_text(encoding="utf-8"))
    assert aged.count(f'"reader_rule":"{READER_RULE}"') == aged.count("\n")
    path.write_text(aged, encoding="utf-8")
    reason = reason.format(path=path)
    forbidden = Workers(classify=FORBIDDEN, render=FORBIDDEN)

    with pytest.raises(ValueError, match=re.escape(reason)):
        audit(options(out, workers=forbidden))

    with pytest.raises(ValueError, match=re.escape(reason)):
        plan(options(out, workers=forbidden))

    assert path.read_text(encoding="utf-8") == aged

    path.write_text("", encoding="utf-8")
    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS

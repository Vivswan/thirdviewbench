"""The audit's dry run as a report mode, over the synthetic sessions under tests/data/audit/synthetic and copy sets of the hand-written log.

A records folder written under an earlier reader rule is read by the dry run and counted under the
rule of today, every turn done, `0 grown`, no growth and no gap, while a run refuses it by rule; a
record whose window the log strictly extends counts as grown, a turn after the session's last
recorded turn as growth with the log's modification time said, and a turn between recorded turns
as a gap; the plan line carries the units and the turns by kind; no call is made on either path,
the classify stand-in that exits on its first request standing in; a session's plan is a function
of the set of its copies, the same over every permutation of them as the walk summarized them, with
and without a units list, over the named copy sets, and the dry run's plan line and notices are the
same forward and reversed; the dry run keeps no Session past the walk; a folder
written under another threshold or block gate is read under the settings its records carry, where a
run refuses it; and under --list-units the dry run says one line per unit the plan line counts,
from the plans the figures are summed from, so the kinds counted over the lines are the figures.
"""

import gc
import json
import os
import re
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path

import pytest
from helpers.audit import (
    DATA,
    DIVERGENT,
    FORBIDDEN_CLASSIFY,
    ONE,
    QUESTIONS_FILE,
    SESSION_ONE,
    exit_and_stderr,
    options,
)
from helpers.code import CODE, OTHER_CODE

import thirdviewbench.data.audit.run as run_module
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import Plan
from thirdviewbench.contracts.sessions import READER_RULE, HarnessSessionId
from thirdviewbench.data.audit.run import (
    Gathered,
    Options,
    Plans,
    SessionPlan,
    Workers,
    audit,
    dry_run,
    plan,
    plan_line,
    plan_of,
    session_plan,
    unit_lines,
)
from thirdviewbench.data.audit.walk.units import LOG_REFUSED, TURN_MISSING, read_units
from thirdviewbench.data.audit.walk.walk import Known, Session

LOGS = DATA / "synthetic" / "sessions"
RECORDS = "records.jsonl"

# The rule that shipped before the current one, which a stored record may carry.
PREVIOUS_RULE = "2026-12-28.1"

# The growth notice: the session, the count and the log's modification time, read off the file.
GROWTH_LINE = re.compile(
    r"^session [0-9a-f]{8}: 1 turn\(s\) after its last recorded turn, "
    r"the log modified \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00$"
)

# The classify worker that exits on its first request: a dry run that reached it would die.
NO_CALLS = Workers(classify=FORBIDDEN_CLASSIFY)

# Two listed units the synthetic paths do not hold, example ids: a session no log holds, and a uuid no copy of a held session has.
OTHER_SESSION = "0f0f0f0f-0f0f-4f0f-8f0f-0f0f0f0f0f0f"
OTHER_UUID = "0f0f0001-0000-4000-8000-000000000000"
GONE_UUID = "0e0e0001-0000-4000-8000-000000000000"

# A unit's label and leaves, a positive on a measured leaf and a negative on none.
POSITIVE = {"label": "positive", "leaves": ["too_long"]}
NEGATIVE = {"label": "negative", "leaves": []}


@pytest.fixture(scope="module")
def fresh(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """records.jsonl as a fresh audit over the synthetic sessions writes it, through the stand-in classify worker."""

    out = tmp_path_factory.mktemp("audit") / "out"
    audit(options(out, paths=(LOGS,)))

    return (out / RECORDS).read_bytes()


def folder_with(tmp_path: Path, data: bytes) -> Path:
    """An --out folder under tmp_path holding `data` as its records.jsonl."""

    folder = tmp_path / "out"
    folder.mkdir()
    (folder / RECORDS).write_bytes(data)

    return folder


def under_rule(data: bytes, rule: str) -> bytes:
    """The file as a run under `rule` wrote it: the rule field alone otherwise."""

    return data.replace(
        f'"reader_rule":"{READER_RULE}"'.encode(), f'"reader_rule":"{rule}"'.encode()
    )


def by_session(data: bytes) -> dict[str, list[dict[str, object]]]:
    """The records by session id, in file order."""

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for line in data.split(b"\n"):
        if line:
            document = json.loads(line)
            grouped[str(document["session_id"])].append(document)

    return grouped


def walk_order() -> list[str]:
    """The synthetic sessions in the order the walk meets them, their files sorted by path, each log's first record naming its session: the order the dry run selects them in."""

    return [
        str(json.loads(path.read_text(encoding="utf-8").splitlines()[0])["sessionId"])
        for path in sorted(LOGS.iterdir())
    ]


def test_a_folder_under_an_earlier_rule_is_counted_by_the_dry_run_and_refused_by_a_run(
    fresh: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dry run reads the records under the earlier rule and counts under today's: every session done, no unit of any kind, `0 grown` on the plan line, no turn kept; a run over the same folder refuses it at its first line by rule, before any call."""

    folder = folder_with(tmp_path, under_rule(fresh, PREVIOUS_RULE))
    run = options(folder, paths=(LOGS,), workers=NO_CALLS)

    planned = plan(run)

    assert (planned.done, planned.selected) == (planned.sessions, 0)
    assert (planned.units, planned.grown, planned.growth, planned.gaps) == (0, 0, 0, 0)
    assert plan_line(planned) == (
        f"plan: {planned.sessions} sessions, 0 selected, 0 units for 0 turns, 0 grown, "
        "0 growth, 0 gaps, 0 calls at least"
    )
    assert "kept" not in capsys.readouterr().err
    with pytest.raises(
        ValueError,
        match=r"records\.jsonl:1: written under another reader rule: a new --out",
    ):
        audit(run)


def test_the_dry_run_tells_a_grown_window_a_turn_after_the_last_record_and_a_gap_apart(
    fresh: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three sessions changed one way each: a record whose window the log now extends is grown, a session missing its last record has one turn of growth, said with the log's modification time, and a session missing a middle record has one gap.

    The plan carries the three counts.
    """

    grouped = by_session(fresh)
    first, second, third = [
        session for session, records in grouped.items() if len(records) >= 4
    ][:3]
    grouped[first][0]["after_closed"] = False
    del grouped[second][-1]
    del grouped[third][1]
    data = b"".join(
        json.dumps(record, separators=(",", ":")).encode() + b"\n"
        for records in grouped.values()
        for record in records
    )
    folder = folder_with(tmp_path, data)

    planned = plan(options(folder, paths=(LOGS,), workers=NO_CALLS))

    assert (planned.units, planned.grown, planned.growth, planned.gaps) == (3, 1, 1, 1)
    assert planned.selected == 3
    growth_lines = [
        line for line in capsys.readouterr().err.splitlines() if "modified" in line
    ]
    assert len(growth_lines) == 1 and GROWTH_LINE.match(growth_lines[0])
    assert growth_lines[0].startswith(f"session {second[:8]}:")


def compact(document: dict[str, object]) -> bytes:
    """A line as the audit writes one, no space in it."""

    return json.dumps(document, separators=(",", ":")).encode()


def test_the_last_recorded_turn_comes_from_the_records_so_two_copies_of_a_log_count_alike_in_either_order(
    fresh: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session recorded but for two middle turns, walked as a prefix copy ending inside the gap and as the complete log, in either order: the listed gap turn is one gap, never growth, and no log is said to have grown.

    The last recorded turn is the records' own and sits past the prefix's end.
    """

    grouped = by_session(fresh)
    session, records = next(
        (session, records)
        for session, records in grouped.items()
        if Path(str(records[0]["path"])).name == "coding-phone.jsonl"
    )
    by_index = {int(str(record["turn_index"])): record for record in records}
    grouped[session] = [
        record for record in records if int(str(record["turn_index"])) not in (2, 3)
    ]
    folder = folder_with(
        tmp_path,
        b"".join(
            compact(record) + b"\n"
            for records in grouped.values()
            for record in records
        ),
    )
    log = Path(str(records[0]["path"]))
    lines = log.read_bytes().split(b"\n")
    users = [index for index, line in enumerate(lines) if b'"type": "user"' in line]
    prefix = tmp_path / "prefix.jsonl"
    prefix.write_bytes(b"\n".join(lines[: users[3] + 1]) + b"\n")
    listed = tmp_path / "units.jsonl"
    listed.write_text(
        json.dumps(
            {
                "session": session,
                "uuid": by_index[2]["uuid"],
                "label": "positive",
                "leaves": ["too_long"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    units = read_units(listed)

    counted = []
    for paths in ((prefix, log), (log, prefix)):
        run = replace(options(folder, paths=paths, workers=NO_CALLS), units=units)
        planned = plan(run)
        counted.append((planned.units, planned.grown, planned.growth, planned.gaps))
        assert "modified" not in capsys.readouterr().err

    assert counted == [(1, 0, 0, 1), (1, 0, 0, 1)]


def test_the_report_mode_runs_from_the_command_line_with_no_model_and_no_endpoint_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`audit run --dry-run` over a fresh --out takes no --model and no endpoint group, prints the plan line alone on stdout and nothing on stderr, writes nothing; the same line without --dry-run is the usage error naming --model."""

    out = tmp_path / "out"
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        "--out",
        str(out),
        "--log-format",
        "claude-code",
    ]

    args = build_parser().parse_args([*argv, "--dry-run"])
    args.run(args)

    assert capsys.readouterr() == (
        (
            "plan: 8 sessions, 8 selected, 93 units for 93 turns, 0 grown, 0 growth, "
            "93 gaps, 93 calls at least\n"
        ),
        "",
    )
    assert not out.exists()

    code, err = exit_and_stderr(argv)
    assert code == 2
    assert err.rstrip().endswith(
        "error: --model: required to run; --dry-run, which constructs no client, takes none"
    )


def test_the_report_mode_lists_every_unit_it_counts_under_dry_run_alone(
    fresh: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--dry-run --list-units` over a fresh --out prints one `: gap` line per turn a run would record, then the plan line byte for byte as without the flag, nothing on stderr and nothing written.

    The lines are the turns a fresh run wrote, the sessions in walk order and the turns by the
    record's turn_index, each by session id, uuid and that index. `--list-units` without
    `--dry-run` is the usage error naming both flags.
    """

    out = tmp_path / "out"
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        "--out",
        str(out),
        "--log-format",
        "claude-code",
    ]
    args = build_parser().parse_args([*argv, "--dry-run"])
    args.run(args)
    plan_alone = capsys.readouterr()
    grouped = by_session(fresh)

    args = build_parser().parse_args([*argv, "--dry-run", "--list-units"])
    args.run(args)

    said = capsys.readouterr()
    *listed, last = said.out.splitlines()
    assert (last + "\n", said.err) == (plan_alone.out, "")
    assert listed == [
        f"unit {session} {record['uuid']} turn {record['turn_index']}: gap"
        for session in walk_order()
        for record in sorted(
            grouped[session], key=lambda record: int(str(record["turn_index"]))
        )
    ]
    assert len(listed) == 93
    assert not out.exists()

    code, err = exit_and_stderr([*argv, "--list-units"])
    assert code == 2
    assert err.rstrip().endswith(
        "error: --list-units: takes --dry-run, whose units it lists"
    )


def test_the_unit_lines_count_by_kind_to_the_plan_line_figures_over_a_mixed_folder(
    fresh: bytes, tmp_path: Path
) -> None:
    """Over a folder with a grown turn, a growth turn, two gaps and a listed unit off the paths of each kind, --list-units says one line per unit the plan line counts and nothing else: the kinds counted over the lines are the plan's figures.

    A turn line names the session id, the uuid and the record's own turn_index, so the operator
    matches it to records.jsonl by its numbers; a line for a unit off the paths names the session
    id, the uuid and the kind's word. The chosen sessions come in selection order, the
    walk's and not the ids', the turns of one by index whatever the file's order, then the units
    off the paths in file order.
    """

    grouped = by_session(fresh)
    first, second, third = [
        session for session in walk_order() if len(grouped[session]) >= 4
    ][:3]
    assert [first, second, third] != sorted((first, second, third))
    grouped[first][0]["after_closed"] = False
    grown = grouped[first][0]
    growth = grouped[second].pop()
    later_gap, gap = grouped[third].pop(2), grouped[third].pop(1)
    folder = folder_with(
        tmp_path,
        b"".join(
            compact(record) + b"\n"
            for records in grouped.values()
            for record in records
        ),
    )
    listed = tmp_path / "units.jsonl"
    listed.write_text(
        "".join(
            json.dumps(unit) + "\n"
            for unit in (
                {"session": first, "uuid": grown["uuid"], **POSITIVE},
                {"session": second, "uuid": growth["uuid"], **POSITIVE},
                {"session": third, "uuid": later_gap["uuid"], **POSITIVE},
                {"session": third, "uuid": gap["uuid"], **POSITIVE},
                {"session": first, "uuid": GONE_UUID, **NEGATIVE},
                {"session": OTHER_SESSION, "uuid": OTHER_UUID, **NEGATIVE},
            )
        ),
        encoding="utf-8",
    )
    run = replace(
        options(folder, paths=(LOGS,), workers=NO_CALLS), units=read_units(listed)
    )

    plans = dry_run(run)
    lines = list(unit_lines(plans))
    planned = plan_of(plans)

    assert Counter(line.rsplit(": ", 1)[1] for line in lines) == {
        "grown": planned.grown,
        "growth": planned.growth,
        "gap": planned.gaps,
        LOG_REFUSED: planned.log_refused,
        TURN_MISSING: planned.turn_missing,
    }
    assert (planned.grown, planned.growth, planned.gaps) == (1, 1, 2)
    assert (planned.log_refused, planned.turn_missing) == (1, 1)
    assert lines == [
        f"unit {first} {grown['uuid']} turn {grown['turn_index']}: grown",
        f"unit {second} {growth['uuid']} turn {growth['turn_index']}: growth",
        f"unit {third} {gap['uuid']} turn {gap['turn_index']}: gap",
        f"unit {third} {later_gap['uuid']} turn {later_gap['turn_index']}: gap",
        f"unit {first} {GONE_UUID}: {TURN_MISSING}",
        f"unit {OTHER_SESSION} {OTHER_UUID}: {LOG_REFUSED}",
    ]


def test_a_folder_under_an_earlier_rule_and_another_code_pin_is_counted_by_the_report_mode_and_refused_by_a_run(
    fresh: bytes, tmp_path: Path
) -> None:
    """Records carrying an earlier reader rule and a historical code pin, as a forwarded file written after the pin under the old rule does, are counted by the report mode, nothing grown, and refused by a run at the first line by code."""

    ours = compact({"code": CODE.model_dump()})[1:-1]
    theirs = compact({"code": OTHER_CODE.model_dump()})[1:-1]
    data = under_rule(fresh, PREVIOUS_RULE).replace(ours, theirs)
    assert data.count(theirs) == fresh.count(b"\n")
    folder = folder_with(tmp_path, data)
    run = options(folder, paths=(LOGS,), workers=NO_CALLS)

    planned = plan(run)

    assert (planned.units, planned.grown, planned.growth, planned.gaps) == (0, 0, 0, 0)
    with pytest.raises(
        ValueError, match=r"^records\.jsonl:1: written under another code: a new --out$"
    ):
        audit(run)


@pytest.mark.parametrize(
    ("setting", "written", "flag"),
    [("threshold", 0.7, "--threshold"), ("block_gate", 0.05, "--block-gate")],
    ids=["another threshold", "another block gate"],
)
def test_a_folder_under_another_threshold_or_block_gate_is_counted_by_the_report_mode_and_refused_by_a_run(
    setting: str, written: float, flag: str, fresh: bytes, tmp_path: Path
) -> None:
    """A folder written under a threshold or block gate the command's default is not is read by the report mode under the setting its records carry, and refused by a run under the default at its first line by the flag, as before.

    A run tuned past the defaults leaves such a folder. The plan is the one over the folder as
    written, every session done, with the default and with another value given alike; a run's
    records would extend under another setting, so its refusal stays.
    """

    records = [record for records in by_session(fresh).values() for record in records]
    for record in records:
        record[setting] = written
    folder = folder_with(
        tmp_path, b"".join(compact(record) + b"\n" for record in records)
    )
    default = options(folder, paths=(LOGS,), workers=NO_CALLS)
    given = replace(default, **{setting: 0.9})

    planned = plan(default)

    assert plan(given) == planned
    assert (planned.done, planned.selected, planned.units) == (planned.sessions, 0, 0)
    with pytest.raises(
        ValueError,
        match=rf"^records\.jsonl:1: written under another {flag}: a new --out$",
    ):
        audit(default)


# The hand-written log's session id as its lines spell it, and a variant per copy made from it, so six sessions come from one log.
SESSION_ONE_BYTES = SESSION_ONE.encode()

# The modification time a case sets on the first copy grown, 2023-11-14T22:13:20+00:00, and the latest it sets on any copy, 2027-01-15T08:00:00+00:00.
FIRST_MODIFIED = 1_700_000_000
LATEST_MODIFIED = 1_800_000_000

# A copy set as a named case builds it: the --out folder audited before the copies grew, the copies to walk, and the appended turns a units list names, each by its session id and uuid.
type CopySet = tuple[Path, list[Path], list[tuple[str, str]]]

# The plan's figures a case pins: units, grown, growth, gaps.
type Figures = tuple[int, int, int, int]

# The growth a case's plans carry, per session with a turn after its last recorded one, in session-id order: the id, how many such turns over every copy, and the latest modification time over the copies holding one.
type Growth = tuple[tuple[str, int, int], ...]

# A named case: how it is built, the figures every order gives without a list and with the appended turns listed, and the growth both give.
type Case = tuple[Callable[[Path], CopySet], Figures, Figures, Growth]


def session_bytes(number: int) -> bytes:
    """The session id of the copy at `number`, the hand-written id with its first group counted up."""

    return f"{number + 2:08d}".encode() + SESSION_ONE_BYTES[8:]


def written(
    tmp_path: Path, name: str, lines: list[bytes], modified: int | None = None
) -> Path:
    """A copy of the hand-written log under its own folder, holding `lines`, its modification time set when given."""

    copy = tmp_path / name / "one.jsonl"
    copy.parent.mkdir(exist_ok=True)
    copy.write_bytes(b"".join(lines))
    if modified is not None:
        os.utime(copy, (modified, modified))

    return copy


def turn_at(lines: list[bytes], number: int) -> tuple[str, str]:
    """The session id and uuid of the user turn at line `number` of a log, 1-based."""

    record = json.loads(lines[number - 1])

    return str(record["sessionId"]), str(record["uuid"])


def divergent_pair_and_partial(
    tmp_path: Path, divergent_first: bool = False
) -> CopySet:
    """ONE's first four lines and DIVERGENT audited, in either order, the fifth line appended to the first copy, and a third copy holding the fourth and fifth lines alone, modified later than the first."""

    lines = ONE.splitlines(keepends=True)
    first = written(tmp_path, "a", lines[:4])
    second = written(tmp_path, "b", DIVERGENT.splitlines(keepends=True))
    out = tmp_path / "out"
    audited = (second, first) if divergent_first else (first, second)
    audit(options(out, paths=audited))
    first.write_bytes(b"".join(lines[:5]))
    os.utime(first, (FIRST_MODIFIED, FIRST_MODIFIED))
    third = written(tmp_path, "c", lines[3:5], LATEST_MODIFIED)

    return out, [first, second, third], [turn_at(lines, 5)]


def divergent_pair_reversed_and_partial(tmp_path: Path) -> CopySet:
    """The same copy set with DIVERGENT audited before the first copy."""

    return divergent_pair_and_partial(tmp_path, divergent_first=True)


def four_copies_two_appended(tmp_path: Path) -> CopySet:
    """The pair audited, the first copy extended through the seventh line, a third copy of lines four and seven, a fourth of lines two to four and seven, each with its own modification time, the fourth's the latest."""

    lines = ONE.splitlines(keepends=True)
    first = written(tmp_path, "a", lines[:4])
    second = written(tmp_path, "b", DIVERGENT.splitlines(keepends=True))
    out = tmp_path / "out"
    audit(options(out, paths=(first, second)))
    first.write_bytes(b"".join(lines[:7]))
    os.utime(first, (FIRST_MODIFIED, FIRST_MODIFIED))
    third = written(tmp_path, "c", [lines[3], lines[6]], FIRST_MODIFIED + 100_000)
    fourth = written(tmp_path, "d", [*lines[1:4], lines[6]], LATEST_MODIFIED)

    return out, [first, second, third, fourth], [turn_at(lines, 5), turn_at(lines, 7)]


def shorter_prefix_fourth(tmp_path: Path) -> CopySet:
    """As the four copies, the fourth a prefix through the fifth line instead, so two windows of one appended turn exist, one extending the other."""

    out, copies, appended = four_copies_two_appended(tmp_path)
    lines = ONE.splitlines(keepends=True)
    copies[3].write_bytes(b"".join(lines[:5]))
    os.utime(copies[3], (LATEST_MODIFIED, LATEST_MODIFIED))

    return out, copies, appended


def identical_growing_copies(tmp_path: Path) -> CopySet:
    """One copy audited through the fourth line, then two byte-identical copies through the fifth with different modification times."""

    lines = ONE.splitlines(keepends=True)
    first = written(tmp_path, "a", lines[:4])
    out = tmp_path / "out"
    audit(options(out, paths=(first,)))
    first.write_bytes(b"".join(lines[:5]))
    os.utime(first, (FIRST_MODIFIED, FIRST_MODIFIED))
    second = written(tmp_path, "b", lines[:5], LATEST_MODIFIED)

    return out, [first, second], [turn_at(lines, 5)]


def single_copy(tmp_path: Path) -> CopySet:
    """One copy audited through the fourth line, then grown by the fifth, its modification time set."""

    lines = ONE.splitlines(keepends=True)
    first = written(tmp_path, "a", lines[:4])
    out = tmp_path / "out"
    audit(options(out, paths=(first,)))
    first.write_bytes(b"".join(lines[:5]))
    os.utime(first, (FIRST_MODIFIED, FIRST_MODIFIED))

    return out, [first], [turn_at(lines, 5)]


def empty_records(tmp_path: Path) -> CopySet:
    """A copy through the fifth line and a second through the fourth, over an --out never audited."""

    lines = ONE.splitlines(keepends=True)
    first = written(tmp_path, "a", lines[:5])
    second = written(tmp_path, "b", lines[:4])

    return tmp_path / "out", [first, second], [turn_at(lines, 5)]


def interleaved_sessions(tmp_path: Path) -> CopySet:
    """Two sessions audited through their fourth line, one of them in two copies: the recorded copy, the other session grown by its fifth line, and a grown copy of the first, modified later; the notices come in session-id order whatever the copy order."""

    lines = ONE.splitlines(keepends=True)
    other = [line.replace(SESSION_ONE_BYTES, session_bytes(0)) for line in lines]
    recorded = written(tmp_path, "a", lines[:4])
    growing_other = written(tmp_path, "b", other[:4])
    out = tmp_path / "out"
    audit(options(out, paths=(recorded, growing_other)))
    growing_other.write_bytes(b"".join(other[:5]))
    os.utime(growing_other, (FIRST_MODIFIED, FIRST_MODIFIED))
    grown_copy = written(tmp_path, "c", lines[:5], LATEST_MODIFIED)

    return (
        out,
        [recorded, growing_other, grown_copy],
        [turn_at(lines, 5), turn_at(other, 5)],
    )


# The named copy sets, codex's crafts among them.
CASES: dict[str, Case] = {
    "the divergent pair and the partial third": (
        divergent_pair_and_partial,
        (2, 1, 1, 0),
        (1, 0, 1, 0),
        ((SESSION_ONE, 1, LATEST_MODIFIED),),
    ),
    "the divergent pair audited the other way round, and the partial third": (
        divergent_pair_reversed_and_partial,
        (2, 1, 1, 0),
        (1, 0, 1, 0),
        ((SESSION_ONE, 1, LATEST_MODIFIED),),
    ),
    "four copies, two appended turns, distinct modification times": (
        four_copies_two_appended,
        (3, 1, 2, 0),
        (2, 0, 2, 0),
        ((SESSION_ONE, 2, LATEST_MODIFIED),),
    ),
    "the shorter prefix as the fourth copy": (
        shorter_prefix_fourth,
        (3, 1, 2, 0),
        (2, 0, 2, 0),
        ((SESSION_ONE, 2, LATEST_MODIFIED),),
    ),
    "two byte-identical growing copies": (
        identical_growing_copies,
        (2, 1, 1, 0),
        (1, 0, 1, 0),
        ((SESSION_ONE, 1, LATEST_MODIFIED),),
    ),
    "a single copy": (
        single_copy,
        (2, 1, 1, 0),
        (1, 0, 1, 0),
        ((SESSION_ONE, 1, FIRST_MODIFIED),),
    ),
    "the empty records": (empty_records, (2, 0, 0, 2), (1, 0, 0, 1), ()),
    "two sessions interleaved, one in two copies": (
        interleaved_sessions,
        (4, 2, 2, 0),
        (2, 0, 2, 0),
        (
            (session_bytes(0).decode(), 1, FIRST_MODIFIED),
            (SESSION_ONE, 1, LATEST_MODIFIED),
        ),
    ),
}


def notice_of(session_id: str, turns: int, modified: int) -> str:
    """The growth notice the dry run says for a session: the id's first eight digits, the count of turns after its last recorded one, and the latest modification time in UTC to the second."""

    latest = datetime.fromtimestamp(modified, UTC).isoformat(timespec="seconds")

    return (
        f"session {session_id[:8]}: {turns} turn(s) after its last recorded turn, "
        f"the log modified {latest}"
    )


def planner_inputs(
    run: Options, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[Gathered, Known, tuple[str, ...], Plan]:
    """One dry run's walk and records, caught where the planner reads them, with the growth notices the run said and the plan it summed.

    Every copy as the walk summarized it, by session and in the order met; the turns
    records.jsonl holds; the notices in the order said; the plan line's figures.
    """

    caught: list[tuple[Gathered, Known]] = []
    plans = run_module.session_plans

    def catching(
        found: Gathered, known: Known, listed: Mapping[str, set[str]] | None
    ) -> dict[HarnessSessionId, SessionPlan]:
        caught.append((found, known))
        return plans(found, known, listed)

    monkeypatch.setattr(run_module, "session_plans", catching)
    capsys.readouterr()
    planned = plan(run)
    notices = tuple(
        line for line in capsys.readouterr().err.splitlines() if "modified" in line
    )
    ((found, known),) = caught

    return found, known, notices, planned


def order_free(planned: SessionPlan) -> SessionPlan:
    """The plan with the selecting copy's place, the one field the walk's order sets, reduced to whether the session has one."""

    return replace(planned, first=None if planned.first is None else 0)


def plans_under(
    order: Sequence[int],
    found: Gathered,
    known: Known,
    listed: Mapping[str, set[str]] | None,
) -> dict[HarnessSessionId, SessionPlan]:
    """Every session's plan were the walk to meet the copies in `order`, by their places in the forward walk: each copy's place renumbered to the order's, and a session's copies in that order, as the walk hands them to the planner."""

    place = {met: at for at, met in enumerate(order)}

    return {
        session_id: order_free(
            session_plan(
                sorted(
                    (replace(copy, met=place[copy.met]) for copy in copies),
                    key=lambda copy: copy.met,
                ),
                known.recorded.get(session_id, {}),
                known.last.get(session_id, ()),
                None if listed is None else listed.get(session_id, set()),
            )
        )
        for session_id, copies in found.copies.items()
    }


@pytest.mark.parametrize("name", list(CASES), ids=list(CASES))
def test_the_session_plan_is_the_same_in_every_order_of_the_copies(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The planner reads the set of a session's copies and nothing of their order: over every permutation of the copies one dry run's walk summarized, every session's plan is the forward order's, with and without the appended turns listed.

    Each copy's place is renumbered to the order's, and an order that differs is named by its
    copies. The named case's figures are pinned both ways, and the growth per session with its
    latest time, the one over every copy holding a growth turn, a partial copy anchoring nothing
    among them; the forward dry run says one notice per growing session, in session-id order,
    with that count and that time, and its plan line's figures are the every-turn figures.
    """

    build, every_turn, appended_only, growth = CASES[name]
    out, copies, appended = build(tmp_path)
    found, known, said, planned = planner_inputs(
        options(out, paths=tuple(copies), workers=NO_CALLS), monkeypatch, capsys
    )
    names = {
        copy.met: copy.log.path.parent.name
        for summarized in found.copies.values()
        for copy in summarized
    }
    listed: dict[str, set[str]] = {}
    for session_id, uuid in appended:
        listed.setdefault(session_id, set()).add(uuid)

    assert sorted(names) == list(range(len(copies)))
    assert said == tuple(notice_of(*fact) for fact in growth)
    assert (planned.units, planned.grown, planned.growth, planned.gaps) == every_turn
    for wanted, figures in ((None, every_turn), (listed, appended_only)):
        forward = plans_under(range(len(copies)), found, known, wanted)
        differing = [
            [names[met] for met in order]
            for order in permutations(range(len(copies)))
            if plans_under(order, found, known, wanted) != forward
        ]

        assert differing == [], (
            f"the plan differs from the forward order's under the copy orders {differing}"
        )
        plans = list(forward.values())
        assert (
            sum(each.units for each in plans),
            sum(len(each.grown) for each in plans),
            sum(len(each.growth) for each in plans),
            sum(len(each.gaps) for each in plans),
        ) == figures
        assert (
            tuple(
                (session_id, len(each.growth), each.modified)
                for session_id, each in sorted(forward.items())
                if each.growth
            )
            == growth
        )


def dry_run_said(
    run: Options, capsys: pytest.CaptureFixture[str]
) -> tuple[Plans, tuple[str, ...]]:
    """One dry run's plans and the growth notices it said."""

    capsys.readouterr()
    plans = dry_run(run)
    notices = tuple(
        line for line in capsys.readouterr().err.splitlines() if "modified" in line
    )

    return plans, notices


def test_the_dry_run_plans_and_says_the_same_forward_and_reversed_though_it_selects_the_sessions_the_other_way_round(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Through the whole dry run, the walk and the notices included: the interleaved copies forward and reversed give one plan and the same two notices, while the reversed walk selects the two sessions the other way round.

    The notices come in ascending session-id order, each with its session's own latest time.
    """

    out, copies, _ = interleaved_sessions(tmp_path)

    forward, said = dry_run_said(
        options(out, paths=tuple(copies), workers=NO_CALLS), capsys
    )
    reversed_plans, said_reversed = dry_run_said(
        options(out, paths=tuple(copies[::-1]), workers=NO_CALLS), capsys
    )

    assert len(forward.chosen) == 2
    assert list(reversed_plans.chosen) == list(forward.chosen)[::-1]
    assert (plan_of(reversed_plans), said_reversed) == (plan_of(forward), said)
    planned = plan_of(forward)
    assert (planned.units, planned.grown, planned.growth, planned.gaps) == (4, 2, 2, 0)
    assert said == (
        (
            f"session {session_bytes(0)[:8].decode()}: 1 turn(s) after its last recorded "
            "turn, the log modified 2023-11-14T22:13:20+00:00"
        ),
        (
            "session 11111111: 1 turn(s) after its last recorded turn, "
            "the log modified 2027-01-15T08:00:00+00:00"
        ),
    )


def test_the_dry_run_keeps_no_session_past_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Six sessions audited through their fourth line and grown by a fifth, planned under --limit 1: when the plans are read off the summaries, no Session the walk handed over is alive, the dry run having kept none."""

    logs = tmp_path / "logs"
    logs.mkdir()
    lines = ONE.splitlines(keepends=True)
    copies = []
    for number in range(6):
        own = [line.replace(SESSION_ONE_BYTES, session_bytes(number)) for line in lines]
        copy = logs / f"session-{number}.jsonl"
        copy.write_bytes(b"".join(own[:4]))
        copies.append((copy, own))
    out = tmp_path / "out"
    audit(options(out, paths=(logs,)))
    for copy, own in copies:
        copy.write_bytes(b"".join(own[:5]))

    handed: list[weakref.ReferenceType[Session]] = []
    walk = run_module.walk

    def watched(*arguments: object) -> Iterator[object]:
        for given in walk(*arguments):
            if isinstance(given, Session):
                handed.append(weakref.ref(given))
            yield given

    monkeypatch.setattr(run_module, "walk", watched)
    plans = run_module.session_plans
    live: list[int] = []

    def counting(*arguments: object) -> object:
        gc.collect()
        live.append(sum(reference() is not None for reference in handed))
        return plans(*arguments)

    monkeypatch.setattr(run_module, "session_plans", counting)
    planned = plan(options(out, paths=(logs,), workers=NO_CALLS, limit=1))

    assert (planned.selected, planned.grown, planned.growth, planned.gaps) == (
        1,
        1,
        1,
        0,
    )
    assert len(handed) == 6
    assert live == [0]


def test_the_plan_selects_the_sessions_the_run_selects_under_a_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fully recorded copy of one session met first, a growing other session, then a growing copy of the first: under --limit 1 the plan selects the session the run would and says its growth alone.

    The run selects by the first copy met with a turn to audit, so the other session comes first.
    """

    lines = ONE.splitlines(keepends=True)
    other = [line.replace(SESSION_ONE_BYTES, session_bytes(0)) for line in lines]
    recorded = written(tmp_path, "a", lines[:4])
    growing_other = written(tmp_path, "b", other[:4])
    out = tmp_path / "out"
    audit(options(out, paths=(recorded, growing_other)))
    growing_other.write_bytes(b"".join(other[:5]))
    grown_copy = written(tmp_path, "c", lines[:5])

    capsys.readouterr()
    planned = plan(
        options(
            out, paths=(recorded, growing_other, grown_copy), workers=NO_CALLS, limit=1
        )
    )
    notices = [
        line for line in capsys.readouterr().err.splitlines() if "modified" in line
    ]

    assert (planned.sessions, planned.selected) == (2, 1)
    assert (planned.units, planned.grown, planned.growth, planned.gaps) == (2, 1, 1, 0)
    assert [line.split(":")[0] for line in notices] == [
        f"session {session_bytes(0)[:8].decode()}"
    ]

"""No line of the audit or the draft names a log by its name: every site names a log by its position, and a planted basename reaches none of them.

The sites, enumerated from the modules' uses of a log's name: the refused log's line and record
(walk.aside_line over RefusedLog), the words a read log is named by and the notices built from
them (Log.place through the walk's builder, cover.read_again and cover.publish), the death line
past the retries (WorkerError.reading over Log.place), and the draft's lines, which come through
the same walk. The static half holds the two trees to it: no place and no death line is applied
to a log's name or its given path, and the check's own planted reds show it flags each form.
"""

import re
from pathlib import Path

import pytest

from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.data.audit.records.cover import LogChangedError, Seen, read_again
from thirdviewbench.data.audit.walk.walk import Reading, aside_line, session_files
from thirdviewbench.workers import PACKAGE, ROOT, WorkerError

# A log's name as a listing may have stored it, which no line may carry.
PLANTED = "planted-basename"

# The two trees whose lines name logs: the audit's and the draft's.
TREES = (
    PACKAGE / "src" / "thirdviewbench" / "data" / "audit",
    PACKAGE / "src" / "thirdviewbench" / "data" / "build" / "draft",
)

# A place or a death line built over a log's name or its given path: file_place, log_place or
# WorkerError.reading applied to a .name or a .given, the form two lines once took and the forms
# the Place type alone would leave to a type checker no gate runs.
NAMED_PLACE = re.compile(r"\b(?:file_place|log_place|reading)\([^)]*\.(?:name|given)\b")

# One red per site and attribute, each a form the check must flag.
PLANTED_RED = (
    "error.reading(log.name)",
    "error.reading(log.given)",
    "log_place(log.name, under)",
    "log_place(log.given, under)",
    "file_place(log.name)",
    "file_place(log.given)",
)

# The forms the trees hold now, each over a position or a records file, which the check must pass.
LIVE = (
    "error.reading(logs[earliest].place)",
    "log_place(len(seen), under)",
    "file_place(path)",
)


def test_every_line_names_a_log_by_its_position_and_the_planted_basename_reaches_none(
    tmp_path: Path,
) -> None:
    """A log walked under a planted basename is named by its position in the refused line, the death line and the changed-since-read notice, the basename in none of them."""

    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / f"{PLANTED}.jsonl").write_bytes(b"")

    (log,) = session_files([folder], Reading("claude-code"))
    refused = aside_line(RefusedLog(log=log.ordinal, under=log.under, exit_code=1))
    died = str(WorkerError(Path("sessions.mts"), 3, "").reading(log.place))
    with pytest.raises(LogChangedError) as changed:
        read_again(tmp_path / "gone.jsonl", Seen("0" * 64, set(), log.place))

    lines = [str(log.place), refused, died, str(changed.value)]
    assert lines[:3] == [
        "log 1 under path 1",
        "log 1 under path 1: the sessions worker refused, exit 1",
        "sessions.mts died, exit 3, while reading log 1 under path 1 or a log after it",
    ]
    assert lines[3].startswith("log 1 under path 1: ")
    assert [line for line in lines if PLANTED in line] == []


def test_the_check_flags_each_planted_form_and_passes_the_live_ones() -> None:
    """The check's own red: a place or a death line over a .name or a .given is flagged in each of its forms, and the forms the trees hold, each over a position, pass."""

    assert [line for line in PLANTED_RED if not NAMED_PLACE.search(line)] == []
    assert [line for line in LIVE if NAMED_PLACE.search(line)] == []


def test_the_trees_apply_no_place_or_death_line_to_a_logs_name_or_given_path() -> None:
    """The static half: under the audit and the draft no file_place, log_place or reading is applied to a .name or a .given.

    So neither a log's name nor its given path reaches a line through a place or the death line,
    whatever a later site does with the position.
    """

    offenders = [
        f"{path.relative_to(ROOT)}:{number}"
        for tree in TREES
        for path in sorted(tree.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if NAMED_PLACE.search(line)
    ]

    assert offenders == []

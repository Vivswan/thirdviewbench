"""The store of the flagged logs: --store, THIRDVIEWBENCH_STORE and the repository-relative default, one folder every run shares; every flagged log published from its bytes, a line per session; both readers through the index.

The one publication every writer lands a copy through is pinned here too.
"""

import argparse
import ast
import errno
import fcntl
import fnmatch
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import pytest
from helpers.audit import (
    LOGS,
    ONE,
    QUESTIONS_FILE,
    READING,
    SESSION_ONE,
    SESSION_THREE,
    SESSION_TWO,
    SESSIONS_STAND_IN,
    TWO,
    WORKERS,
    carrying,
    copies,
    copy_name,
    exit_and_stderr,
    expected_counts,
    files_under,
    index_lines,
    ledger_lines,
    never_reached,
    options,
    records_text,
    store_at,
    under_stand_ins,
)
from helpers.classify import stand_in
from helpers.endpoint import AUDIT_ARGV

import thirdviewbench.data.audit.cli as cli_module
import thirdviewbench.data.audit.records.cover as cover_module
import thirdviewbench.data.audit.walk.walk as walk_module
from thirdviewbench.arguments import STORE_VARIABLE, session_store
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import Copy, Counts
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
)
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.retry import Clock, Retry
from thirdviewbench.data.audit.records.cover import INDEX, Store, copied_sessions
from thirdviewbench.data.audit.report import run_beside
from thirdviewbench.data.audit.run import Workers, audit
from thirdviewbench.workers import PACKAGE, SCRIPTS

# A folder inside the checkout where git would track it, which --out refuses and --store must too.
TRACKED = str(PACKAGE / "src" / "store-out")

# The pushback turn of the first log, the one positive the hand-written logs hold.
PUSHBACK_UUID = "0a0a0003-0000-4000-8000-000000000000"

# The first log cut after its pushback turn, before the reply that closes the turn's window.
SHORT = b"".join(ONE.splitlines(keepends=True)[:3])

# The first log with a lone surrogate in a turn, which the sessions worker refuses whole.
REFUSED = ONE.replace(b'"Thanks."', b'"Thanks. \\ud800"')

# The first log cut after the reply that closes the pushback turn's window: the turn is covered, the later turns are not held.
FIVE = b"".join(ONE.splitlines(keepends=True)[:5])

# The second log with its third turn flagged, so a log holding both sessions has a positive in each.
TWO_FLAGGED = TWO.replace(b"padding. [too_long]", b"padding. [object=reply][too_long]")

# The first log rewritten under the same session and turn ids: another reply and other reader text, which the audit never classified.
REWORDED = ONE.replace(b"a.txt, b.txt.", b"Just a.txt.").replace(
    b'"Thanks."', b'"Cheers."'
)

# A store failure during the run, by construction, and the words after the flag the run refuses it with: a directory at the index's name, a truncated index line, a line naming a copy the store lacks.
# A path a planted OS error names in its own strerror, as a library may fill it: the shape no line may carry.
PLANTED_PATH = "/planted-strerror/sessions.jsonl"

STORE_FAULTS = {
    "a directory at the index": f"{INDEX}: Is a directory",
    "a truncated index": f"{INDEX}:1: json_invalid",
    "a missing indexed copy": (
        f"{INDEX}:1 names {copy_name(ONE)} of session {SESSION_ONE}, which is not in the store"
    ),
}

# One of three writers of the race pin: released together by the go file, publish the log into three stores in turn, meet the others right before each replace, a barrier with a deadline, and count each replacement that lands.
WRITERS_AT_THE_REPLACE = """
import hashlib
import os
import sys
import time
from pathlib import Path

from thirdviewbench.data.audit.records.cover import Seen, Store, publish

log, base, go, ledger, session = sys.argv[1:]
replaced = Path.replace
digest = hashlib.sha256(Path(log).read_bytes()).hexdigest()
seen = Seen(digest, {session}, "log 1 under path 1")


def met_then_replaced(self, target):
    arrivals = Path(base) / f"arrivals-{self.parent.name}"
    arrivals.mkdir(exist_ok=True)
    (arrivals / str(os.getpid())).touch()
    deadline = time.monotonic() + 1.5
    while len(list(arrivals.iterdir())) < 3 and time.monotonic() < deadline:
        time.sleep(0.001)
    replaced(self, target)
    with Path(ledger).open("a", encoding="utf-8") as lines:
        lines.write(f"{self.parent.name}\\n")


Path.replace = met_then_replaced
while not Path(go).exists():
    time.sleep(0.001)
for number in range(3):
    folder = Path(base) / str(number)
    publish(Store(str(folder), folder, "--store"), Path(log).read_bytes(), seen)
"""

# The two parts of the recovery pin by the pid in their names: the interrupted writer's short one and the complete one, in either order.
PART_PIDS = {"short first": ("1", "2"), "complete first": ("2", "1")}

# The one-off migration of a store from the earlier naming, as the operator runs it.

# One writer of the concurrency pin: once released by the go file, publish the log into forty stores as fast as it can.
WRITER = """
import hashlib
import sys
import time
from pathlib import Path

from thirdviewbench.data.audit.records.cover import Seen, Store, publish

log, base, go, session = sys.argv[1:]
digest = hashlib.sha256(Path(log).read_bytes()).hexdigest()
seen = Seen(digest, {session}, "log 1 under path 1")
while not Path(go).exists():
    time.sleep(0.001)
for number in range(40):
    folder = Path(base) / str(number)
    publish(Store(str(folder), folder, "--store"), Path(log).read_bytes(), seen)
"""

# The store's default under a checkout, by its parts.
UNDER_MAIN = ("work", "audit", "sessions")


class Injection(NamedTuple):
    """How a pin breaks one store operation: the module or class and the attribute stood in for, the errnos raised in turn when the call's path or descriptor is the store's, and the names it fires on.

    Attributes:
        module: the module or class whose attribute is stood in for.
        attribute: the operation's name on it.
        codes: the two errnos the stand-in raises, one per run of the case.
        files: a pattern over the file's name it fires on, or None for the store and any file of it.
    """

    module: ModuleType | type
    attribute: str
    codes: tuple[int, int]
    files: str | None


# Every operation the store makes on the filesystem, from the folder check to the files' close, as a case of the injections applied together, the last one's kind the line's: one seeded run meets each in turn.
STORE_OPERATIONS: dict[str, tuple[Injection, ...]] = {
    "the store's folder check": (
        Injection(Path, "stat", (errno.EIO, errno.EACCES), None),
    ),
    "making the store": (Injection(Path, "mkdir", (errno.EACCES, errno.EROFS), None),),
    "opening the index": (Injection(os, "open", (errno.EACCES, errno.EMFILE), INDEX),),
    "locking the index": (Injection(fcntl, "flock", (errno.EIO, errno.ENOLCK), INDEX),),
    "reading the index": (
        Injection(Path, "read_bytes", (errno.EIO, errno.EACCES), INDEX),
    ),
    "listing the store": (Injection(os, "scandir", (errno.EIO, errno.EACCES), None),),
    "listing the store's entries": (
        Injection(Path, "iterdir", (errno.EIO, errno.EACCES), None),
    ),
    "a file's kind in a listing": (
        Injection(Path, "stat", (errno.EIO, errno.EACCES), "*.part"),
    ),
    "a copy's existence": (
        Injection(Path, "stat", (errno.ENAMETOOLONG, errno.EIO), "*.jsonl"),
    ),
    "reading a copy": (
        Injection(Path, "read_bytes", (errno.EIO, errno.EACCES), copy_name(ONE)),
    ),
    "removing a part": (
        Injection(Path, "unlink", (errno.EACCES, errno.EPERM), "*.part"),
    ),
    "renaming a part into place": (
        Injection(Path, "replace", (errno.EIO, errno.EXDEV), "*.part"),
    ),
    "preparing a copy for the walker": (
        Injection(Path, "resolve", (errno.EIO, errno.EACCES), "*.jsonl"),
    ),
    "the index's size": (Injection(os, "fstat", (errno.EIO, errno.EBADF), INDEX),),
    "the index's last byte": (
        Injection(os, "pread", (errno.EIO, errno.EACCES), INDEX),
    ),
    "opening a part": (Injection(os, "open", (errno.EACCES, errno.EROFS), "*.part"),),
    "writing a part": (Injection(os, "write", (errno.ENOSPC, errno.EIO), "*.part"),),
    "writing the index": (Injection(os, "write", (errno.ENOSPC, errno.EIO), INDEX),),
    "a part's fsync": (Injection(os, "fsync", (errno.ENOSPC, errno.EIO), "*.part"),),
    "the index's fsync": (Injection(os, "fsync", (errno.ENOSPC, errno.EIO), INDEX),),
    "closing a part": (Injection(os, "close", (errno.EIO, errno.ENOSPC), "*.part"),),
    "closing the index": (Injection(os, "close", (errno.EIO, errno.ENOSPC), INDEX),),
    "removing a part a writer could not write": (
        Injection(os, "write", (errno.ENOSPC, errno.EIO), "*.part"),
        Injection(Path, "unlink", (errno.EACCES, errno.EPERM), f"*.{os.getpid()}.part"),
    ),
}

# Every operation the migration makes on a store of its own, beyond the publication's: the folder check, the listing and each entry's kind in it, a copy prepared for the walker, read, and removed once carried over.
MIGRATION_OPERATIONS: dict[str, tuple[Injection, ...]] = {
    "the store's folder check": (
        Injection(Path, "stat", (errno.EIO, errno.EACCES), None),
    ),
    "listing the store": (Injection(os, "scandir", (errno.EACCES, errno.EIO), None),),
    "listing the store's entries": (
        Injection(Path, "iterdir", (errno.EACCES, errno.EIO), None),
    ),
    "a file's kind in the listing": (
        Injection(Path, "stat", (errno.EIO, errno.EACCES), "*.jsonl"),
    ),
    "preparing a copy for the walker": (
        Injection(Path, "resolve", (errno.EIO, errno.EACCES), "*.jsonl"),
    ),
    "reading the copy": (
        Injection(Path, "read_bytes", (errno.EIO, errno.EACCES), "*.jsonl"),
    ),
    "removing the carried-over copy": (
        Injection(Path, "unlink", (errno.EACCES, errno.EPERM), "*.jsonl"),
    ),
}

# The walker's own probe of a log it is handed, the folder check through the reader walk.py imports by name: a copy of the store reaches it as a prepared record, so the probe never touches the store.
WALKER_PROBE = Injection(
    walk_module, "is_folder_at", (errno.EIO, errno.EACCES), "*.jsonl"
)

# The Path methods, os functions and readers/unread.py probes that touch the filesystem: outside the store's boundary, none of them may be called on a file of the store.
FILESYSTEM_CALLS = {
    "chmod",
    "close",
    "exists",
    "found_at",
    "is_file_at",
    "is_folder_at",
    "is_link_at",
    "is_there",
    "flock",
    "fstat",
    "fsync",
    "glob",
    "is_dir",
    "is_file",
    "iterdir",
    "listdir",
    "lstat",
    "mkdir",
    "open",
    "pread",
    "read",
    "read_bytes",
    "read_text",
    "readlink",
    "remove",
    "rename",
    "replace",
    "resolve",
    "rglob",
    "rmdir",
    "scandir",
    "stat",
    "touch",
    "unlink",
    "write",
    "write_bytes",
    "write_text",
}

# A file at the first log's hash name holding other bytes: the log cut to 128 bytes, a damaged destination, and the log with one character changed at the same length.
DAMAGED = ONE[:128]
SAME_LENGTH = ONE.replace(b'"Thanks."', b'"Thanks!"')

# A store's resolved path length at which a copy's name crosses the system's path limit, and the file the refusal names: the copy at its existence check, the part a writer could not open; at 4,000 everything fits.
PATH_LIMIT_CASES = {4027: "the copy", 4023: "the part", 4000: None}

# The lock, the part, the index line and the paths: the cover's own, which no other module imports.
PRIMITIVES = {"copy_file", "index_place", "part_file", "read_index"}


def stored(content: bytes, session_id: str = SESSION_ONE) -> Copy:
    """The copy these bytes make in the store, under the session id."""

    return Copy(
        session_id=session_id, sha256=sha256(content).hexdigest(), bytes=len(content)
    )


def seeded(store: Path, content: bytes, session_id: str) -> Copy:
    """A copy of `content` put in the store under `session_id` by hand, file and index line, as an earlier run would leave it."""

    copy = stored(content, session_id)
    store.mkdir(parents=True, exist_ok=True)
    (store / copy_name(content)).write_bytes(content)
    with (store / INDEX).open("a", encoding="utf-8") as index:
        index.write(copy.model_dump_json() + "\n")

    return copy


def test_a_flagged_log_is_copied_once_into_the_store_whatever_the_run_folder(
    tmp_path: Path,
) -> None:
    """One store serves every run: the first run writes the copy and one index line, a rerun into the same --out and a run into another --out write nothing new, and each run's counts.json names the one copy by its hash.

    A per-run copy, kept under each --out, copied the same log again under every run folder
    that flagged it.
    """

    store = tmp_path / "store"
    first = tmp_path / "first"
    second = tmp_path / "second"
    copy = stored(ONE)

    one = audit(replace(options(first), store=store_at(store)))
    written = (store / copy_name(ONE)).stat().st_mtime_ns
    again = audit(replace(options(first), store=store_at(store)))
    other = audit(replace(options(second), store=store_at(store)))

    assert copies(store) == [copy_name(ONE)]
    assert (store / copy_name(ONE)).read_bytes() == ONE
    assert (store / copy_name(ONE)).stat().st_mtime_ns == written
    assert index_lines(store) == [copy.model_dump_json()]
    assert (one.copies, again.copies, other.copies) == ([copy], [copy], [copy])
    assert (other.turns, other.positives, other.uncovered) == (6, 1, [])
    assert sorted(path.name for path in second.iterdir()) == [
        "counts.json",
        "records.jsonl",
    ]


@pytest.mark.parametrize(
    ("flag", "variable", "taken"),
    [
        ("flag", None, "flag"),
        (None, "variable", "variable"),
        ("flag", "variable", "flag"),
    ],
    ids=["flag", "variable", "flag over variable"],
)
def test_the_command_line_takes_the_store_from_the_flag_else_from_the_variable(
    flag: str | None,
    variable: str | None,
    taken: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The copies go where --store says, else where THIRDVIEWBENCH_STORE says, the flag over a set variable; counts.json names the one taken as given, the flag's trailing slash kept, and the other store is never made.

    The environment is read when the command runs, never at import, so a shell that exports the
    variable after the install is read too.
    """

    stores = {"flag": tmp_path / "flag", "variable": tmp_path / "variable"}
    spelled = {"flag": f"{stores['flag']}/", "variable": str(stores["variable"])}
    out = tmp_path / "out"
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(out),
    ]
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    if flag is not None:
        argv.extend(["--store", spelled[flag]])
    if variable is not None:
        monkeypatch.setenv(STORE_VARIABLE, spelled[variable])
    under_stand_ins(monkeypatch)

    args = build_parser().parse_args(argv)
    args.run(args)

    printed = Counts.model_validate_json(capsys.readouterr().out)
    assert (printed.store, printed.copies) == (spelled[taken], [stored(ONE)])
    assert copies(stores[taken]) == [copy_name(ONE)]
    assert [name for name, path in stores.items() if path.exists()] == [taken]
    assert sorted(path.name for path in out.iterdir()) == [
        "counts.json",
        "records.jsonl",
    ]


@pytest.mark.parametrize(
    ("flag", "variable"),
    [(None, None), ("", "elsewhere"), (None, "")],
    ids=["neither", "empty flag over a set variable", "empty variable"],
)
def test_with_neither_the_store_is_work_audit_sessions_under_the_main_checkout(
    flag: str | None,
    variable: str | None,
    checkout: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no flag and no variable, or an empty value in either spelling, the store is work/audit/sessions under the main checkout, the folder the originals sit in, given by its path; the variable's folder is never made.

    Pinned in a checkout of this repository's ignore rules made for the test, so the real
    checkout's store is never asked about or made.
    """

    spelled = {"elsewhere": str(tmp_path / "elsewhere"), "": ""}
    monkeypatch.setattr("thirdviewbench.arguments.ROOT", checkout)
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    if variable is not None:
        monkeypatch.setenv(STORE_VARIABLE, spelled[variable])
    expected = checkout.resolve().joinpath(*UNDER_MAIN)

    found = session_store(flag, argparse.ArgumentParser())

    assert found == Store(str(expected), expected, "--store (default)")
    assert not expected.exists()
    assert not (tmp_path / "elsewhere").exists()


def test_the_bare_run_makes_the_default_store_under_the_default_out_on_first_use(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The bare command, no --out and no --store, writes its records to work/audit under the main checkout and copies its flagged log into work/audit/sessions beneath it, made at the first copy, and counts.json names the store as given.

    The store sits under the default --out, both durable; a store that had to exist first, or
    that --out could not hold, would refuse the normal run on a fresh clone.
    """

    monkeypatch.setattr("thirdviewbench.arguments.ROOT", checkout)
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    under_stand_ins(monkeypatch)
    out = checkout.resolve() / "work" / "audit"
    expected = checkout.resolve().joinpath(*UNDER_MAIN)

    args = build_parser().parse_args(
        ["audit", "run", "--questions", str(QUESTIONS_FILE), str(LOGS), *AUDIT_ARGV]
    )
    args.run(args)

    printed = Counts.model_validate_json(capsys.readouterr().out)
    assert printed.store == str(expected)
    assert (out / "records.jsonl").exists()
    assert copies(expected) == [copy_name(ONE)]
    assert index_lines(expected) == [stored(ONE).model_dump_json()]


def test_a_counts_json_with_every_field_reads_unchanged_whatever_sits_beside_it(
    tmp_path: Path,
) -> None:
    """A counts.json already in the current shape reads as written, an old-form sessions/ folder beside it or not: the fill is keyed on each field's absence alone, and a file that is no mapping is still refused by place."""

    out = tmp_path / "out"
    (out / "sessions").mkdir(parents=True)
    (
        out / "sessions" / f"{SESSION_TWO}-{sha256(TWO).hexdigest()[:8]}.jsonl"
    ).write_bytes(TWO)
    counts = out / "counts.json"
    counts.write_text(expected_counts(out), encoding="utf-8")
    records = out / "records.jsonl"
    records.write_text("", encoding="utf-8")

    read = run_beside(records)
    counts.write_text('"not a mapping"', encoding="utf-8")

    assert read == Counts.model_validate_json(expected_counts(out))
    with pytest.raises(ValueError, match=r"^counts\.json: ") as refused:
        run_beside(records)
    assert str(out) not in str(refused.value)


def test_a_log_grown_since_its_copy_is_a_second_copy_under_a_new_hash_that_the_rerun_names(
    tmp_path: Path,
) -> None:
    """A log that grew after its copy was made is copied again under its new hash, beside the earlier snapshot with a second index line, and the rerun's counts.json names the new copy alone, since its re-audited positive rests on it.

    A copy replaced in place, or named by session id alone, would lose the snapshot the earlier
    records were scored on.
    """

    store = tmp_path / "store"
    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(SHORT)
    run = replace(options(out, paths=(log,)), store=store_at(store))

    first = audit(run)
    log.write_bytes(ONE)
    second = audit(run)

    assert (first.copies, second.copies) == ([stored(SHORT)], [stored(ONE)])
    assert copies(store) == sorted([copy_name(SHORT), copy_name(ONE)])
    assert (store / copy_name(SHORT)).read_bytes() == SHORT
    assert index_lines(store) == [
        stored(SHORT).model_dump_json(),
        stored(ONE).model_dump_json(),
    ]
    assert (second.positives, second.uncovered) == (1, [])


def test_the_run_folder_holds_the_records_and_the_store_the_copies(
    tmp_path: Path,
) -> None:
    """With --store set, each file kind has one home: --out the records and the counts, the store the copies and their index; counts.json names the store, and nothing else under --out does."""

    out, store = tmp_path / "out", tmp_path / "store"

    counts = audit(replace(options(out), store=store_at(store)))

    assert [name for name, _ in files_under(out)] == ["counts.json", "records.jsonl"]
    assert [name for name, _ in files_under(store)] == sorted([copy_name(ONE), INDEX])
    assert counts.store == str(store)
    assert carrying(out, str(store)) == ["counts.json"]


@pytest.mark.parametrize(
    "under",
    [SESSION_THREE, SESSION_ONE],
    ids=["another session's", "the positive's own session's"],
)
def test_the_cover_reads_the_positives_copies_alone_through_the_index(
    under: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A copy the sessions worker refuses, indexed under another session id, is never read: the run says no refusal and ends sound. Indexed under the positive's own session it is read, said, and holds none, so the log is copied beside it.

    The store holds every run's copies, so a run that walked the whole store would pay for
    every copy and stop at any one it cannot read.
    """

    store = tmp_path / "store"
    planted = seeded(store, REFUSED, under)

    counts = audit(replace(options(tmp_path / "out"), store=store_at(store)))

    err = capsys.readouterr().err
    refused = "--store: copy 1 of the store: the sessions worker refused, exit 1"
    assert (refused in err) == (under == SESSION_ONE)
    assert copy_name(REFUSED) not in err
    assert (counts.uncovered, counts.copies) == ([], [stored(ONE)])
    assert index_lines(store) == [
        planted.model_dump_json(),
        stored(ONE).model_dump_json(),
    ]
    assert copies(store) == sorted([copy_name(REFUSED), copy_name(ONE)])


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        (
            stored(ONE).model_dump_json() + "\n",
            f" names {copy_name(ONE)} of session {SESSION_ONE}, which is not in the store",
        ),
        ("not json\n", ": json_invalid"),
        ('{"session_id": "11111111-1111-4111-8111-111111111111"}\n', ": sha256"),
    ],
    ids=[
        "a copy named and missing",
        "a line that is no JSON",
        "a line outside the contract",
    ],
)
def test_an_index_line_naming_a_missing_copy_or_no_copy_is_refused_by_place(
    line: str, kind: str, tmp_path: Path
) -> None:
    """An index line naming a copy the store does not hold, or one that is no copy, ends the run naming the store's words, the index line and the kind, never the store's path. Read as no copy, the run would copy the log again and hide the loss."""

    store = tmp_path / "store"
    store.mkdir()
    (store / INDEX).write_text(line, encoding="utf-8")

    with pytest.raises(
        ValueError, match=re.escape(f"--store: {INDEX}:1{kind}")
    ) as refused:
        audit(replace(options(tmp_path / "out"), store=store_at(store)))

    assert str(store) not in str(refused.value)


@pytest.mark.parametrize(
    ("touch", "planted", "place"),
    [
        (
            lambda store: store.files("*.part"),
            "zzToken414.part",
            "--store: a listed file",
        ),
        (Store.is_folder, "/planted/zzToken414.part", "--store"),
    ],
    ids=["a listing", "the folder probe"],
)
def test_a_store_file_the_system_will_not_stat_is_refused_by_its_role_never_its_name(
    touch: Callable[[Store], object],
    planted: str,
    place: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listed file whose stat the system refuses is refused as "--store: a listed file: <the errno's words>", and the store's own folder as "--store: <the words>".

    A listed name is a stored value, which once reached the line through the error's filename,
    from a listing and from the folder probe alike.
    """

    store = tmp_path / "store"
    store.mkdir()
    (store / "zzToken414.part").write_bytes(b"")
    stat = Path.stat

    def denied(path: Path, **kwargs: bool) -> os.stat_result:
        if path == store or path.name == "zzToken414.part":
            raise PermissionError(errno.EACCES, "Permission denied", planted)
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(ValueError) as refused:
        touch(store_at(store))

    assert str(refused.value) == f"{place}: Permission denied"
    assert "zzToken414" not in str(refused.value)


def test_a_store_that_cannot_be_read_is_refused_never_read_as_empty(
    tmp_path: Path,
) -> None:
    """A store the run cannot read would otherwise read as no copies and copy every positive's log again, hiding the loss. A file where the folder should be is one such."""

    store = tmp_path / "store"
    store.write_text("not a folder", encoding="utf-8")

    with pytest.raises(
        ValueError, match=re.escape(f"--store: {INDEX}: Not a directory")
    ):
        audit(replace(options(tmp_path / "out"), store=store_at(store)))


def test_a_positive_whose_copy_and_log_are_both_gone_is_named_in_counts_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A positive whose copy went with the store and whose log is gone cannot be covered. Passing it silently would hide a missing raw file from the reader."""

    store = tmp_path / "store"
    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    audit(replace(options(out, paths=(log,)), store=store_at(store)))
    shutil.rmtree(store)
    log.unlink()

    counts = audit(
        replace(options(out, paths=(LOGS / "two.jsonl",)), store=store_at(store))
    )

    assert (counts.uncovered, counts.copies) == ([PUSHBACK_UUID], [])
    assert "1 positive turn(s) with no saved copy" in capsys.readouterr().err
    assert copies(store) == []


def test_a_copy_in_place_with_no_line_of_its_own_gets_the_line_when_its_log_is_flagged_again(
    tmp_path: Path,
) -> None:
    """A copy on disk with no index line is indexed by the next cover that saves its log: the line appended, the file left as it was, and nothing appended again after.

    Read as present and left silent, the copy would be invisible to every later run.
    """

    store = tmp_path / "store"
    store.mkdir()
    (store / copy_name(ONE)).write_bytes(ONE)
    landed = (store / copy_name(ONE)).stat().st_mtime_ns

    counts = audit(replace(options(tmp_path / "out"), store=store_at(store)))
    again = audit(replace(options(tmp_path / "again"), store=store_at(store)))

    assert index_lines(store) == [stored(ONE).model_dump_json()]
    assert (store / copy_name(ONE)).stat().st_mtime_ns == landed
    assert (counts.copies, again.copies) == ([stored(ONE)], [stored(ONE)])


@pytest.mark.parametrize("by_flag", [True, False], ids=["flag", "variable"])
def test_a_store_where_git_would_track_it_is_refused_as_out_is(
    by_flag: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store inside the checkout where git would track it exits 2 naming the rule and the flag or the variable that carried it, before any worker.

    Copies under a tracked folder would be staged with the next add, as --out's guard says of the
    records.
    """

    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    monkeypatch.setattr(cli_module, "audit", never_reached)
    monkeypatch.setattr(cli_module, "print_plan", never_reached)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(tmp_path / "out"),
        "--dry-run",
    ]
    if by_flag:
        argv.extend(["--store", TRACKED])
    else:
        monkeypatch.setenv(STORE_VARIABLE, TRACKED)

    code, err = exit_and_stderr(argv)

    named = "--store" if by_flag else STORE_VARIABLE
    assert code == 2
    assert f"{named}:" in err and "would track" in err
    assert not (tmp_path / "out").exists()


def test_every_flagged_log_is_saved_as_it_stands_so_a_rotated_log_stays_covered_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run over a log whose positive a shorter snapshot already covers still saves the log as it stands, under its own hash: after the log rotates, its later turns' windows are held by that copy, and a rerun buys nothing.

    The incident: a run over five lines, then one over the full log, left the five-line hash
    alone in the store.
    """

    store, out = tmp_path / "store", tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(ledger))
    run = replace(options(out, paths=(log,)), store=store_at(store))

    log.write_bytes(FIVE)
    first = audit(run)
    log.write_bytes(ONE)
    second = audit(run)
    bought = len(ledger_lines(ledger, "requests.jsonl"))
    log.unlink()
    third = audit(replace(run, paths=(empty,)))

    assert (first.copies, copies(store)) == (
        [stored(FIVE)],
        sorted([copy_name(FIVE), copy_name(ONE)]),
    )
    assert index_lines(store) == [
        stored(FIVE).model_dump_json(),
        stored(ONE).model_dump_json(),
    ]
    assert stored(ONE) in second.copies
    assert (third.uncovered, third.run.calls) == ([], 0)
    assert len(ledger_lines(ledger, "requests.jsonl")) == bought


def test_two_runs_copying_one_log_at_once_land_one_file_and_one_index_line(
    tmp_path: Path,
) -> None:
    """Two processes copying one log into forty stores at once, released together, leave in each store one copy, one index line and no part behind, both ending sound.

    The incident: one shared part name failed a quarter of the renames, and a fifth of the stores
    got a second index line.
    """

    log = tmp_path / "one.jsonl"
    log.write_bytes(ONE)
    base = tmp_path / "stores"
    go = tmp_path / "go"
    argv = [sys.executable, "-c", WRITER, str(log), str(base), str(go), SESSION_ONE]

    writers = [subprocess.Popen(argv) for _ in range(2)]
    go.write_text("", encoding="utf-8")
    codes = [writer.wait(timeout=120) for writer in writers]

    stores = sorted(base.iterdir(), key=lambda store: int(store.name))
    assert (codes, len(stores)) == ([0, 0], 40)
    assert [copies(store) for store in stores] == [[copy_name(ONE)]] * 40
    assert [index_lines(store) for store in stores] == [
        [stored(ONE).model_dump_json()]
    ] * 40
    assert [sorted(store.glob("*.part")) for store in stores] == [[]] * 40


@pytest.mark.parametrize(
    "after_lines", [False, True], ids=["before its lines", "after its lines"]
)
def test_a_writer_that_ends_mid_publish_leaves_a_part_the_next_run_sweeps_or_finishes(
    after_lines: bool, tmp_path: Path
) -> None:
    """A writer ending before its lines leaves a part the next cover sweeps and the positive uncovered once its log is gone; one ending after them leaves a part the next reader finishes by the rename, the positive covered.

    Either way the log is gone before the next run.
    """

    store, out = tmp_path / "store", tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    empty = tmp_path / "empty"
    empty.mkdir()
    run = replace(options(out, paths=(log,)), store=store_at(store))
    audit(run)
    (store / copy_name(ONE)).rename(store / f"{sha256(ONE).hexdigest()}.4242.part")
    if not after_lines:
        (store / INDEX).unlink()
    log.unlink()

    again = audit(replace(run, paths=(empty,)))

    assert sorted(store.glob("*.part")) == []
    if after_lines:
        assert (again.uncovered, copies(store)) == ([], [copy_name(ONE)])
    else:
        assert again.uncovered == [PUSHBACK_UUID]
        assert (copies(store), index_lines(store)) == ([], [])


def test_a_log_holding_two_sessions_is_one_copy_indexed_under_each_session(
    tmp_path: Path,
) -> None:
    """A log holding two sessions is one file in the store with an index line per session, so a later run whose positive is in the second session alone finds the copy through its own line, the log gone.

    Indexed under the first session alone, the second session's positive would be uncovered.
    """

    store = tmp_path / "store"
    log = tmp_path / "logs" / "both.jsonl"
    log.parent.mkdir()
    both = ONE + TWO_FLAGGED
    log.write_bytes(both)
    empty = tmp_path / "empty"
    empty.mkdir()
    first, second = tmp_path / "first", tmp_path / "second"
    second.mkdir()

    one = audit(replace(options(first, paths=(log,)), store=store_at(store)))
    lines = records_text(first).splitlines(keepends=True)
    (second / "records.jsonl").write_text(
        "".join(line for line in lines if SESSION_TWO in line), encoding="utf-8"
    )
    log.unlink()
    two = audit(replace(options(second, paths=(empty,)), store=store_at(store)))

    assert (one.positives, copies(store)) == (2, [copy_name(both)])
    assert index_lines(store) == [
        stored(both).model_dump_json(),
        stored(both, SESSION_TWO).model_dump_json(),
    ]
    assert two.uncovered == []
    assert two.copies == [stored(both, SESSION_TWO)]


@pytest.mark.parametrize(
    "under",
    [SESSION_THREE, SESSION_ONE],
    ids=["another session's", "the positive's own session's"],
)
def test_the_sessions_worker_is_handed_the_positives_copies_alone_by_its_ledger(
    under: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By the stand-in worker's ledger of the logs it read, a copy indexed under another session id is never handed to the worker, one under the positive's own session is, and either way the run ends sound naming the positive's copy alone."""

    store = tmp_path / "store"
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(ledger))
    seeded(store, TWO, under)
    stand_ins = replace(WORKERS, sessions=SESSIONS_STAND_IN)
    run = replace(options(tmp_path / "out", workers=stand_ins), store=store_at(store))

    counts = audit(run)

    read = ledger_lines(ledger, "logs.jsonl")
    assert str((LOGS / "one.jsonl").resolve()) in read
    assert (str((store / copy_name(TWO)).resolve()) in read) == (under == SESSION_ONE)
    assert (counts.uncovered, counts.copies) == ([], [stored(ONE)])


@pytest.mark.parametrize("by_flag", [True, False], ids=["flag", "variable"])
def test_a_store_that_is_a_file_is_refused_by_the_command_line_naming_it(
    by_flag: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A --store naming a file exits 2 naming the flag or the variable and the file, before any worker: nothing can be made under it."""

    file = tmp_path / "store"
    file.write_text("not a folder", encoding="utf-8")
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    monkeypatch.setattr(cli_module, "audit", never_reached)
    monkeypatch.setattr(cli_module, "print_plan", never_reached)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(tmp_path / "out"),
        "--dry-run",
    ]
    if by_flag:
        argv.extend(["--store", str(file)])
    else:
        monkeypatch.setenv(STORE_VARIABLE, str(file))

    code, err = exit_and_stderr(argv)

    named = "--store" if by_flag else STORE_VARIABLE
    assert code == 2
    assert f"{named}: a file, not a folder" in err


def test_three_writers_meeting_right_before_the_replace_land_each_copy_once(
    tmp_path: Path,
) -> None:
    """Three processes copying one log into three stores, each meeting the others immediately before its replace, replace exactly once per store: the lock holds from the part through the rename, so the others find the copy landed and write nothing.

    The incident: the lock ended before the rename, and three writers met there replaced three
    times in every store.
    """

    log = tmp_path / "one.jsonl"
    log.write_bytes(ONE)
    base = tmp_path / "stores"
    base.mkdir()
    go = tmp_path / "go"
    ledger = tmp_path / "replacements"
    argv = [sys.executable, "-c", WRITERS_AT_THE_REPLACE]
    argv.extend([str(log), str(base), str(go), str(ledger), SESSION_ONE])

    writers = [subprocess.Popen(argv) for _ in range(3)]
    go.write_text("", encoding="utf-8")
    codes = [writer.wait(timeout=180) for writer in writers]

    stores = [base / str(number) for number in range(3)]
    assert codes == [0, 0, 0]
    assert sorted(ledger.read_text(encoding="utf-8").split()) == ["0", "1", "2"]
    assert [copies(store) for store in stores] == [[copy_name(ONE)]] * 3
    assert [index_lines(store) for store in stores] == [
        [stored(ONE).model_dump_json()]
    ] * 3
    assert [(store / copy_name(ONE)).read_bytes() for store in stores] == [ONE] * 3
    assert [sorted(store.glob("*.part")) for store in stores] == [[]] * 3


@pytest.mark.parametrize("order", ["short first", "complete first"])
def test_recovery_lands_the_complete_part_and_removes_the_short_one_in_either_pid_order(
    order: str, tmp_path: Path
) -> None:
    """An index line with a short part and a complete one beside it is finished with the complete part and the short one removed in the same pass, whichever pid sorts first: the copy reads whole and the positive is covered.

    The incidents: recovery took the first part by pid order, a 128-byte one, and left a short
    file under the full hash; the other order recovered the right bytes but left the short part
    until the next sweep.
    """

    store, out = tmp_path / "store", tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    empty = tmp_path / "empty"
    empty.mkdir()
    run = replace(options(out, paths=(log,)), store=store_at(store))
    audit(run)
    digest = sha256(ONE).hexdigest()
    short, complete = PART_PIDS[order]
    (store / f"{digest}.{short}.part").write_bytes(ONE[:128])
    (store / copy_name(ONE)).rename(store / f"{digest}.{complete}.part")
    log.unlink()

    again = audit(replace(run, paths=(empty,)))

    assert (store / copy_name(ONE)).read_bytes() == ONE
    assert sorted(store.glob("*.part")) == []
    assert (again.uncovered, again.run.calls) == ([], 0)


def test_the_sweep_leaves_a_part_outside_the_stores_name_form_alone(
    tmp_path: Path,
) -> None:
    """The sweep at a cover removes an orphaned part in the store's own name form, the hash, a pid and the suffix, and nothing else ending in .part: a file of another tool's in the folder is not the store's to remove."""

    store = tmp_path / "store"
    store.mkdir()
    orphan = store / f"{sha256(TWO).hexdigest()}.4242.part"
    orphan.write_bytes(TWO[:64])
    other = store / "notes.part"
    other.write_text("not the store's", encoding="utf-8")

    counts = audit(replace(options(tmp_path / "out"), store=store_at(store)))

    assert (orphan.exists(), other.read_text(encoding="utf-8")) == (
        False,
        "not the store's",
    )
    assert (counts.uncovered, sorted(path.name for path in store.glob("*.jsonl"))) == (
        [],
        [copy_name(ONE), INDEX],
    )


@pytest.mark.parametrize(
    "replacement",
    [TWO, REWORDED],
    ids=["another session's log", "the same ids over other text"],
)
def test_a_log_replaced_after_the_walk_publishes_nothing_and_the_earlier_copy_stands(
    replacement: bytes,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A snapshot of the first session audited, the log grown, then replaced at the rerun's first classification request by the second session's log or by the same ids over other text: the rerun says so by the log's name and ordinal and publishes nothing.

    The positive rests on the snapshot's copy and the run ends sound; nothing of the replacement
    reaches the store or counts.json, no part is left behind, and the line names no path. The
    incident: the cover read the path again at the run's end and published the replacement's
    hash under the first session; the same ids over other text passed an id check and were
    published as evidence for text the audit never classified.
    """

    store, out = tmp_path / "store", tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(FIVE)
    run = replace(options(out, paths=(log,)), store=store_at(store))
    audit(run)
    log.write_bytes(ONE)
    swapped: list[bool] = []

    def swapping(
        posting: Posting,
        texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        window: int,
    ) -> Iterator[Classification]:
        if not swapped:
            log.write_bytes(replacement)
            swapped.append(True)

        return stand_in(posting, texts, requests, window)

    capsys.readouterr()

    again = audit(replace(run, workers=Workers(classify=swapping)))

    err = capsys.readouterr().err
    assert swapped and (again.uncovered, again.copies) == ([], [stored(FIVE)])
    assert (copies(store), index_lines(store)) == (
        [copy_name(FIVE)],
        [stored(FIVE).model_dump_json()],
    )
    assert (
        "log 1 under path 1: changed since it was read, so no copy of it is "
        "published; the copies in the store stand"
    ) in err
    assert str(tmp_path) not in err and sorted(store.glob("*.part")) == []


def faulted(store: Path, fault: str) -> None:
    """The store put in the state `fault` names, by construction: a directory at the index's name, a truncated index line, or a line naming a copy that is not there."""

    store.mkdir()
    if fault == "a directory at the index":
        (store / INDEX).mkdir()
    elif fault == "a truncated index":
        (store / INDEX).write_text('{"session_id": "trunc', encoding="utf-8")
    else:
        (store / INDEX).write_text(
            stored(ONE).model_dump_json() + "\n", encoding="utf-8"
        )


@pytest.mark.parametrize("by_flag", [True, False], ids=["flag", "variable"])
@pytest.mark.parametrize("fault", list(STORE_FAULTS))
def test_a_store_failure_during_the_run_names_the_flag_the_index_and_the_kind_never_the_path(
    fault: str, by_flag: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store the run cannot read, named by a relative --store or by the variable, ends the command naming the flag or the variable, the index's name, the line when there is one, and the kind, the store's resolved path nowhere in the line.

    The incident: a directory at sessions.jsonl printed Python's errno text with the absolute
    path, and a truncated index and a missing indexed copy printed the absolute path too.
    """

    faulted(tmp_path / "store", fault)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    under_stand_ins(monkeypatch)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        "out",
    ]
    if by_flag:
        argv.extend(["--store", "store"])
    else:
        monkeypatch.setenv(STORE_VARIABLE, "store")

    code, err = exit_and_stderr(argv)

    named = "--store" if by_flag else STORE_VARIABLE
    assert isinstance(code, str)
    assert f"audit run: {named}: {STORE_FAULTS[fault]}" in code
    assert str(tmp_path) not in code and str(tmp_path) not in err


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (
            OSError(errno.EACCES, f"planted at {PLANTED_PATH}", PLANTED_PATH),
            os.strerror(errno.EACCES),
        ),
        (OSError(f"planted at {PLANTED_PATH}"), "OSError"),
        (PermissionError(f"planted at {PLANTED_PATH}"), "PermissionError"),
    ],
    ids=["an errno with a planted strerror", "no errno", "a subclass with no errno"],
)
def test_the_stores_failure_words_are_the_errnos_or_the_class_never_the_errors_own(
    error: OSError, words: str
) -> None:
    """The store's words for an OS error are the system's for its errno, a closed table, and the error's class alone when it has none: a library's strerror with a path in it, the incident class the injections plant, reaches no line."""

    with (
        pytest.raises(ValueError, match=rf"^--store: a file: {words}$") as refused,
        store_at(Path("/store")).probed("a file"),
    ):
        raise error

    assert PLANTED_PATH not in str(refused.value)


def under_store(target: object, store: Path, files: str | None) -> bool:
    """Whether a call's first argument, a path or a descriptor, is the store or a file of it the case fires on: any when `files` is None, else one whose name matches the pattern."""

    if isinstance(target, int):
        try:
            path = Path(f"/proc/self/fd/{target}").readlink()
        except OSError:
            return False
    else:
        path = Path(os.fspath(target)).absolute()

    if not path.is_relative_to(store):
        return False

    return files is None or fnmatch.fnmatch(path.name, files)


def injecting(
    injection: Injection, code: int, store: Path, fired: list[str]
) -> Callable[..., object]:
    """A stand-in for the operation that raises the OS error `code` when the call is the store's, counting each raise, and the operation itself otherwise.

    The error's strerror is the system's words with a planted path after them, as a library may
    fill it, and the path in it as the system would put it.
    """

    original = getattr(injection.module, injection.attribute)

    def failing(target: object, *rest: object, **named: object) -> object:
        if under_store(target, store, injection.files):
            fired.append(injection.attribute)
            words = f"{os.strerror(code)} at {PLANTED_PATH}"
            raise OSError(code, words, str(target))

        return original(target, *rest, **named)

    return failing


def injected(
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[Injection, ...],
    which: int,
    store: Path,
    fired: list[str],
) -> str:
    """Every injection of the case installed under its errno number `which`, and the system's words for the last one's errno, which the refusal line ends with, never the planted strerror."""

    for injection in case:
        code = injection.codes[which]
        failing = injecting(injection, code, store, fired)
        monkeypatch.setattr(injection.module, injection.attribute, failing)

    return os.strerror(case[-1].codes[which])


def seeded_for_every_operation(tmp_path: Path) -> Path:
    """A store and logs under tmp_path that make one run meet every store operation.

    The first log's copy is left as a complete part with its index line, for the recovery's size,
    rename and the worker's resolve; an orphaned part, for the sweep's removal; a second flagged
    log has no copy, for a part written, synced and renamed and a line appended.

    Returns:
        The store's folder, "store" beside the logs folder "logs".
    """

    store = tmp_path / "store"
    store.mkdir()
    (store / INDEX).write_text(stored(ONE).model_dump_json() + "\n", encoding="utf-8")
    (store / f"{sha256(ONE).hexdigest()}.1.part").write_bytes(ONE)
    (store / f"{sha256(TWO).hexdigest()}.4242.part").write_bytes(TWO[:64])
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "one.jsonl").write_bytes(ONE)
    (logs / "two.jsonl").write_bytes(TWO_FLAGGED)

    return store


@pytest.mark.parametrize("which", [0, 1], ids=["first errno", "second errno"])
@pytest.mark.parametrize(
    "operation", [None, *STORE_OPERATIONS], ids=["no failure", *STORE_OPERATIONS]
)
def test_a_failure_at_any_store_operation_names_the_flag_the_file_and_the_kind_never_a_path(
    operation: str | None, which: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OS error injected at each store operation in turn, from the folder check to the index's close, ends the run with one line naming --store, the file when the operation has one, and the errno's words, and no path under the operator's root.

    With no failure the same run lands both copies.

    The incidents: a copy's existence check past the name limit, the removal of a part that could
    not be written, an EACCES at publication and an EIO at an indexed copy's check all printed the
    resolved path, and an ENOSPC at the index's fsync printed Python's errno line alone.
    """

    store = seeded_for_every_operation(tmp_path)
    fired: list[str] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    kinds: list[str] = []
    before = None
    if operation is not None:

        def before() -> None:
            case = STORE_OPERATIONS[operation]
            kinds.append(injected(monkeypatch, case, which, store, fired))

    under_stand_ins(monkeypatch, before)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        "logs",
        *AUDIT_ARGV,
        "--out",
        "out",
        "--store",
        "store",
    ]

    code, err = exit_and_stderr(argv)

    if operation is None:
        assert code == 0
        assert copies(store) == sorted([copy_name(ONE), copy_name(TWO_FLAGGED)])
        assert index_lines(store) == [
            stored(ONE).model_dump_json(),
            stored(TWO_FLAGGED, SESSION_TWO).model_dump_json(),
        ]
        return

    kind = kinds[0]
    assert len(fired) == len(STORE_OPERATIONS[operation]) and isinstance(code, str)
    assert code.startswith("audit run: --store") and code.endswith(f": {kind}")
    middle = code.removeprefix("audit run: --store").removesuffix(f": {kind}")
    assert "/" not in middle and str(tmp_path) not in code and str(tmp_path) not in err
    assert PLANTED_PATH not in code and PLANTED_PATH not in err


def long_store(tmp_path: Path, length: int) -> Path:
    """A folder under tmp_path whose resolved path is `length` characters long, nested in parts under the name limit, made whole."""

    store = tmp_path.resolve()
    while len(str(store)) < length:
        room = length - len(str(store)) - 1
        assert room >= 1
        part = min(200, room)
        if room - part == 1:
            part -= 1
        store = store / ("s" * part)
    store.mkdir(parents=True)

    return store


@pytest.mark.parametrize("length", list(PATH_LIMIT_CASES))
def test_a_store_whose_copies_cross_the_path_limit_is_refused_by_the_file_and_the_kind_never_the_path(
    length: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative --store whose resolved path lets a copy's name cross the system's path limit passes the output guard and ends the run naming --store, the file and the kind, never the resolved path.

    The copy at its existence check at 4,027 characters, the part a writer could not open at
    4,023, its removal failing the same way; at 4,000 the run completes.

    The incident: the existence check printed the absolute copy path with Errno 36, and four
    characters shorter the failed part's cleanup printed the absolute part path.
    """

    store = long_store(tmp_path, length)
    digest = sha256(ONE).hexdigest()
    named = {"the copy": f"{digest}.jsonl", "the part": f"{digest}.{os.getpid()}.part"}
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    under_stand_ins(monkeypatch)
    relative = os.path.relpath(store, tmp_path)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        "out",
        "--store",
        relative,
    ]

    code, err = exit_and_stderr(argv)

    file = PATH_LIMIT_CASES[length]
    if file is None:
        assert (code, copies(store)) == (0, [copy_name(ONE)])
        return

    assert code == f"audit run: --store: {named[file]}: File name too long"
    assert str(tmp_path) not in err


def called(call: ast.Call) -> str:
    """The name a call is made by: the function's own, or the attribute's for a method call, empty for any other callee."""

    if isinstance(call.func, ast.Name):
        return call.func.id

    if isinstance(call.func, ast.Attribute):
        return call.func.attr

    return ""


def test_the_publication_is_one_operation_of_the_cover_that_every_writer_lands_a_copy_through() -> (
    None
):
    """One function in the package takes the index lock and renames a part into place, cover.publish, which the cover and the migration both call; the lock, the part, the index line and the paths are the cover's own, imported nowhere else.

    They sit outside the cover's __all__, so a second writer cannot carry a publication sequence
    of its own. The incident: the migration kept a copy of the sequence, which an independent
    writer could race as the cover once raced itself.
    """

    package = PACKAGE / "src" / "thirdviewbench"
    cover_file = package / "data" / "audit" / "records" / "cover.py"
    sequences: list[str] = []
    callers: list[str] = []
    imported: set[str] = set()
    for module in sorted([*package.rglob("*.py"), *(PACKAGE / "tests").rglob("*.py")]):
        name = module.relative_to(PACKAGE).as_posix()
        tree = ast.parse(module.read_text(encoding="utf-8"))
        from_cover = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "thirdviewbench.data.audit.records.cover"
            for alias in node.names
        }
        imported |= from_cover
        publishes = module == cover_file or "publish" in from_cover
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue

            calls = {called(c) for c in ast.walk(node) if isinstance(c, ast.Call)}
            if {"locked", "replace"} <= calls:
                sequences.append(f"{name}:{node.name}")
            if publishes and "publish" in calls:
                callers.append(f"{name}:{node.name}")

    assert sequences == ["src/thirdviewbench/data/audit/records/cover.py:publish"]
    assert callers == ["src/thirdviewbench/data/audit/records/cover.py:cover_positives"]
    assert imported <= set(cover_module.__all__)
    assert PRIMITIVES.isdisjoint(cover_module.__all__)


def test_the_walker_never_probes_a_copy_the_store_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure injected at the walker's own folder check of a log, for the store's copies alone, never fires: the copies reach the walker as records the store prepared and checked inside its boundary, so the run completes and lands both copies.

    The incident: the walker probed the resolved copies again, and an EIO there, or a copy past
    the name limit, printed the absolute store path.
    """

    store = seeded_for_every_operation(tmp_path)
    fired: list[str] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(STORE_VARIABLE, raising=False)

    def before() -> None:
        injected(monkeypatch, (WALKER_PROBE,), 0, store, fired)

    under_stand_ins(monkeypatch, before)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        "logs",
        *AUDIT_ARGV,
        "--out",
        "out",
        "--store",
        "store",
    ]

    code, _ = exit_and_stderr(argv)

    assert (code, fired) == (0, [])
    assert copies(store) == sorted([copy_name(ONE), copy_name(TWO_FLAGGED)])


def receiver(call: ast.Call) -> str:
    """The name the call's receiver is bound to, for a method call on a plain name, else empty."""

    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        return call.func.value.id

    return ""


def calls_within(
    node: ast.AST, names: set[str], boundary: str, inside: bool = False
) -> list[tuple[str, bool]]:
    """Every call under the node by one of `names`, with whether it sits inside a `with <x>.<boundary>(...)` block; a call on `self` or `store` is the store's own method, left out."""

    if isinstance(node, ast.With):
        inside = inside or any(
            isinstance(item.context_expr, ast.Call)
            and called(item.context_expr) == boundary
            for item in node.items
        )

    found: list[tuple[str, bool]] = []
    if isinstance(node, ast.Call):
        name = called(node)
        if name in names and receiver(node) not in {"self", "store"}:
            found.append((name, inside))

    for child in ast.iter_child_nodes(node):
        found.extend(calls_within(child, names, boundary, inside))

    return found


def functions_of(module: Path) -> list[ast.FunctionDef]:
    """The module's top-level functions, parsed."""

    tree = ast.parse(module.read_text(encoding="utf-8"))

    return [node for node in tree.body if isinstance(node, ast.FunctionDef)]


def damaged_store(tmp_path: Path, earlier: bool) -> Path:
    """The reader's store: a damaged file at the first log's hash name, a complete indexed part beside it, the index line claiming the log's length, and with `earlier` the intact earlier-named copy too."""

    store = tmp_path / "store"
    store.mkdir()
    digest = sha256(ONE).hexdigest()
    (store / f"{digest}.jsonl").write_bytes(DAMAGED)
    (store / f"{digest}.7.part").write_bytes(ONE)
    (store / INDEX).write_text(stored(ONE).model_dump_json() + "\n", encoding="utf-8")
    if earlier:
        (store / f"{SESSION_ONE}-{digest[:8]}.jsonl").write_bytes(ONE)

    return store


def test_a_damaged_copy_under_its_hash_is_refused_by_the_run_and_the_complete_part_survives(
    tmp_path: Path,
) -> None:
    """A file at the hash name holding other bytes is no landed copy at a run's sweep or recovery either: the run ends by the file and the kind, the complete part beside it and the index untouched.

    The incident: the sweep took the damaged file for the copy in place and removed the complete
    part, the one intact copy left.
    """

    store = damaged_store(tmp_path, earlier=False)
    before = files_under(store)
    refusal = f"--store: {copy_name(ONE)}: bytes do not match the hash"

    with pytest.raises(ValueError, match=re.escape(refusal)):
        audit(replace(options(tmp_path / "out"), store=store_at(store)))

    assert files_under(store) == before


def test_a_copy_whose_bytes_changed_at_the_same_length_under_its_hash_is_refused_never_counted_as_covering(
    tmp_path: Path,
) -> None:
    """An indexed copy whose bytes changed at the same length under its hash name is refused by the file and the kind before the worker reads it, and the file and the index stay as they were.

    The incident: the run read the changed bytes through the worker, counted them as covering
    the positive, and counts.json listed the index line's digest for bytes that no longer hashed
    to it.
    """

    store = tmp_path / "store"
    store.mkdir()
    (store / copy_name(ONE)).write_bytes(SAME_LENGTH)
    (store / INDEX).write_text(stored(ONE).model_dump_json() + "\n", encoding="utf-8")
    refusal = f"--store: {copy_name(ONE)}: bytes do not match the hash"

    with pytest.raises(ValueError, match=re.escape(refusal)):
        audit(replace(options(tmp_path / "out"), store=store_at(store)))

    assert (store / copy_name(ONE)).read_bytes() == SAME_LENGTH
    assert index_lines(store) == [stored(ONE).model_dump_json()]


def test_a_worker_digest_that_disagrees_with_the_index_line_is_refused_and_counts_for_nothing(
    tmp_path: Path,
) -> None:
    """A copy the sessions worker read as other bytes than its index line names, the file changed between the store's check and the worker's read, is refused by the file and the kind, its turns never handed back as covering anything."""

    store = tmp_path / "store"
    store.mkdir()
    (store / copy_name(ONE)).write_bytes(SAME_LENGTH)
    refusal = (
        f"--store: {copy_name(ONE)}: the sessions worker read bytes that do not match "
        "the hash"
    )

    with pytest.raises(ValueError, match=re.escape(refusal)):
        list(
            copied_sessions(
                [stored(ONE)],
                store_at(store),
                SCRIPTS / "sessions.mts",
                READING,
                Retry(),
                Clock(),
            )
        )

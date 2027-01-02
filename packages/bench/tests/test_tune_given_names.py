"""Every tune command names a file as the argument gave it, or by its role in a record, through one reader.

A path a command takes becomes, at the boundary, the given name beside the resolved path; every
later refusal, hash check, second read and vocabulary check renders the given name. The probes
hand each command a symlink whose target has another name, a run under no descriptor left (the
denial the kernel keeps for root too, where a file at mode 000 would not), or a planted OS error
whose words and path are its own, and read the one line for the given name alone.
"""

import errno
import json
import os
import shutil
import signal
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE
from helpers.denial import OPENED, no_descriptor_left, opens_denied
from helpers.tune import given
from helpers.tune_loop import (
    FUNCTIONS,
    brief,
    frozen_and_locked,
    locks_kwargs,
    pair,
    refused,
    round0_kwargs,
    round_zero,
    selftest,
    world,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.tune.inputs import Runs
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.data.tune.constants import FIND
from thirdviewbench.data.tune.frame import Frame
from thirdviewbench.data.tune.rounds import moved_files
from thirdviewbench.data.tune.util import read_lines, read_record, record_file

# The words and the path a planted OS error carries, neither of which reaches a line; the second carries a path in its words, as a library fills them.
PLANTED = OSError(errno.EACCES, "planted words", "planted path")
PLANTED_PATH_WORDS = OSError(
    errno.EACCES, "stored-folder/stored-input.jsonl", "planted path"
)


def linked(target: Path, name: str) -> Path:
    """A symlink beside the target under the given name, the name every line is held to."""

    link = target.with_name(name)
    link.symlink_to(target)

    return link


def clean(line: str, tmp_path: Path, *stored: str) -> None:
    """The line names neither the folder, a stored name, nor the planted error's words or path."""

    assert str(tmp_path) not in line
    for name in (*stored, "planted words", "planted path", "stored-input"):
        assert name not in line, line


def planting(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Every open of a file under `name` raises the planted error from now on: the one open every library reader makes, the hash probes' and a record's own alike, through the readers' regular-file read."""

    opens_denied(monkeypatch, lambda path: PLANTED if path.name == name else None)


def test_locks_name_a_runs_record_through_a_symlink_and_the_unit_outside_the_vocabulary(
    tmp_path: Path,
) -> None:
    """A units file a Runs record names is a stored value: a unit naming a leaf outside the vocabulary is refused by the Runs record as given, the field and the unit's position, never by the units file's or the target's name."""

    root = tmp_path / "work"
    built = world(root)
    lines = built["units"]["random"].read_text(encoding="utf-8").splitlines()
    units = [json.loads(line) for line in lines]
    number = next(n for n, unit in enumerate(units, 1) if unit["label"] == "positive")
    units[number - 1]["leaves"].append("unlisted_leaf")
    stored_units = built["units"]["random"].with_name("stored-units.jsonl")
    stored_units.write_text(
        "".join(json.dumps(unit) + "\n" for unit in units), encoding="utf-8"
    )
    original = built["runs"]["baseline"]["random"]
    stored = original.with_name("stored-runs.json")
    stored.write_text(
        json.dumps(
            {
                **json.loads(original.read_text(encoding="utf-8")),
                "units": str(stored_units),
            }
        ),
        encoding="utf-8",
    )
    kwargs = locks_kwargs(root / "loop", built)
    kwargs["tune"] = [
        f"random={linked(stored, 'given-runs.json')}",
        f"keyword={built['runs']['baseline']['keyword']}",
    ]

    with refused(
        FUNCTIONS,
        "locks",
        rf"given-runs\.json: units: unit {number}: names a leaf outside the loop's "
        "vocabulary$",
    ) as refusal:
        FUNCTIONS.steps.locks(**kwargs)

    clean(str(refusal.value), tmp_path, "stored", "units.jsonl")


def test_the_record_door_opens_nothing_and_leaves_the_read_to_refuse(
    tmp_path: Path,
) -> None:
    """A record given on the line is judged by its .json suffix alone before the read: a missing record passes the door and is the read's refusal by the given name, and under no descriptor left the read names the record as given with the open's words.

    The door once stat'ed the path first, so a missing record was said by the stat and a denied
    one by whichever of the stat and the open came first.
    """

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    record = folder / "given.json"
    record.write_text("{}\n", encoding="utf-8")

    missing = record_file(folder / "missing.json")
    with pytest.raises(ValueError, match=r"^missing\.json: No such file or directory$"):
        read_record(Runs, missing)

    with (
        no_descriptor_left(),
        pytest.raises(ValueError, match=r"^given\.json: Too many open files$"),
    ):
        read_record(Runs, record_file(record))


def test_a_writerless_fifo_in_a_records_place_is_refused_by_its_kind_and_never_waited_on(
    tmp_path: Path,
) -> None:
    """A FIFO named given.json passes the record door, which opens nothing, and is refused by the read at once as `given.json: not a regular file`: the open is non-blocking and the descriptor is judged before it is read.

    The read once opened the path plainly, and a FIFO with no writer held that open for ever;
    the alarm bounds a regression to five seconds.
    """

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    fifo = folder / "given.json"
    os.mkfifo(fifo)

    def expired(_signum: int, _frame: object) -> None:
        raise TimeoutError("the read waited on the FIFO")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(5)
    try:
        with pytest.raises(ValueError, match=r"^given\.json: not a regular file$"):
            read_record(Runs, record_file(fifo))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_selftest_brief_and_validate_name_a_record_given_through_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Runs, Candidate and Tags records and the --baseline set, each given through a symlink, are refused by the link's name.

    The Runs record for its units file's hash, the Candidate record as not the incumbent, the
    Tags record for its shape and again when its second read fails, the set as not the incumbent.
    """

    root = tmp_path / "work"
    built, _, loop = round_zero(FUNCTIONS, root)
    val = built["runs"]["baseline"]["val"]
    stored_runs = val.with_name("stored-runs.json")
    stored_runs.write_text(
        json.dumps(
            {
                **json.loads(val.read_text(encoding="utf-8")),
                "units": str(built["units"]["random"]),
            }
        ),
        encoding="utf-8",
    )
    with refused(FUNCTIONS, "selftest", r"given-runs\.json: ") as on_runs:
        FUNCTIONS.steps.selftest(loop=loop, val=linked(stored_runs, "given-runs.json"))

    selftest(FUNCTIONS, loop, built)
    out = root / "out"
    out.mkdir()
    salt = out / "salt.txt"
    salt.write_text("example-salt\n", encoding="utf-8")
    better = linked(built["candidates"]["better"], "given-candidate.json")
    with refused(
        FUNCTIONS, "brief", r"given-candidate\.json: is not the log's incumbent$"
    ) as on_candidate:
        FUNCTIONS.steps.brief(
            loop=loop, incumbent=better, salt_file=salt, questions=QUESTIONS_FILE
        )

    brief(FUNCTIONS, loop, built, out, "baseline")
    stored_tags = root / "stored-tags.json"
    stored_tags.write_text(json.dumps({"clauses": 5}), encoding="utf-8")
    tags = linked(stored_tags, "given-tags.json")
    sets = {name: built["sets"][name][0] for name in ("baseline", "better")}
    with refused(FUNCTIONS, "validate", r"given-tags\.json: clauses: ") as on_tags:
        FUNCTIONS.steps.validate(
            loop=loop, baseline=sets["baseline"], candidate=sets["better"], tags=tags
        )

    stored_tags.write_text(json.dumps({"clauses": {}}), encoding="utf-8")
    planting(monkeypatch, "stored-tags.json")
    with refused(
        FUNCTIONS, "validate", r"given-tags\.json: Permission denied$"
    ) as on_second_read:
        FUNCTIONS.steps.validate(
            loop=loop, baseline=sets["baseline"], candidate=sets["better"], tags=tags
        )
    monkeypatch.undo()

    baseline = linked(sets["better"], "given-baseline.yaml")
    with refused(
        FUNCTIONS, "validate", r"given-baseline\.yaml: is not the log's incumbent$"
    ) as on_baseline:
        FUNCTIONS.steps.validate(
            loop=loop, baseline=baseline, candidate=sets["better"], tags=tags
        )

    for refusal in (on_runs, on_candidate, on_tags, on_second_read, on_baseline):
        clean(str(refusal.value), tmp_path, "stored", "better.json", "better.yaml")


def test_round0_names_the_first_file_the_system_will_not_open_as_given(
    tmp_path: Path,
) -> None:
    """A file the system will not open is refused by round0 under its given name and the errno's kind, before any of it is read.

    Under no descriptor left, a denial the kernel keeps for root too, the command's first open is
    the baseline question set: a record given on the line is no longer opened by a probe before the
    command reads it.
    """

    root = tmp_path / "work"
    built = world(root)
    loop_root = root / "loop"
    FUNCTIONS.steps.locks(**locks_kwargs(loop_root, built))
    with (
        refused(
            FUNCTIONS, "round0", r"baseline\.yaml: Too many open files$"
        ) as refusal,
        no_descriptor_left(),
    ):
        FUNCTIONS.steps.round0(**round0_kwargs(built, loop_root))

    clean(str(refusal.value), tmp_path, "audit")


def test_the_locked_loops_leaves_name_a_sealed_record_a_pick_and_round_0_by_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under the lock, every leaf names a stored file by its role, never by its path.

    The SealedRuns record given through a symlink is refused by the link's name; a picked
    candidate the system will not open, under no descriptor left, or whose read raises a planted
    error, is said by its round and role; a planted error at the Round 0 hash is said by the loop
    as given and the role.
    """

    root = tmp_path / "work"
    built, loop_root, loop = frozen_and_locked(root)
    stored = root / "out" / "stored-sealed.json"
    stored.write_text(
        json.dumps(
            {
                "baseline": str(built["runs"]["baseline"]["sealed"]),
                "picks": [
                    {
                        "round": 1,
                        "section": FIND,
                        "runs": str(built["runs"]["better"]["sealed"]),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with refused(
        FUNCTIONS, "replay", r"given-sealed\.json: no sealed runs of the played pick"
    ) as on_sealed:
        FUNCTIONS.steps.replay(
            loop=loop,
            sealed=linked(stored, "given-sealed.json"),
            questions=QUESTIONS_FILE,
        )

    rounds = read_lines(RoundRecord, given(loop_root / "rounds.jsonl"))
    picked = rounds[0].sections[FIND].candidate
    assert picked is not None
    pick = Path(picked.path)
    capsys.readouterr()
    with no_descriptor_left():
        moved = moved_files(rounds)
    assert moved[0] == "round 1 find: picked candidate: Too many open files"
    assert len(moved) == len(rounds)
    clean(" ".join(moved), tmp_path, pick.name)

    planting(monkeypatch, pick.name)
    with refused(FUNCTIONS, "rounds verify", "picked candidate file") as on_pick:
        FUNCTIONS.steps.rounds_verify(loop=loop)
    monkeypatch.undo()
    printed = capsys.readouterr().out

    assert printed == "round 1 find: picked candidate: Permission denied\n"
    clean(str(on_pick.value) + printed, tmp_path, pick.name)

    planting(monkeypatch, "round0.json")
    with refused(
        FUNCTIONS,
        "rounds status",
        r"loop\.json: Round 0: Permission denied$",
    ) as on_round0:
        FUNCTIONS.steps.rounds_status(loop=loop)
    monkeypatch.undo()

    for refusal in (on_sealed, on_round0):
        clean(str(refusal.value), tmp_path, "stored")


def exit_line(run: Callable[[], object]) -> str:
    """The one line a leaf of the command tree exits with."""

    with pytest.raises(SystemExit) as caught:
        run()

    return str(caught.value)


def planting_in(
    monkeypatch: pytest.MonkeyPatch, name: str, caller: str, error: OSError = PLANTED
) -> None:
    """The open of a file under `name` that the function `caller` makes, through the readers' regular-file read, raises the planted error from now on; every other open of it stands."""

    def failing(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        # The one open sits in regular_bytes, so the function that reads is two frames up.
        opened_by = sys._getframe(2).f_code.co_name
        if Path(os.fsdecode(path)).name == name and opened_by == caller:
            raise error

        return OPENED(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", failing)


def runs_naming(original: Path, **fields: object) -> Path:
    """A copy of a Runs record beside the original under the stored name, some of its fields replaced, for a symlink to point at."""

    stored = original.with_name("stored-runs.json")
    stored.write_text(
        json.dumps({**json.loads(original.read_text(encoding="utf-8")), **fields}),
        encoding="utf-8",
    )

    return stored


def locks_with(built: dict, root: Path, runs: Path) -> dict:
    """The locks step's arguments over the world, the random Tune runs read from `runs`."""

    kwargs = locks_kwargs(root / "loop", built)
    kwargs["tune"] = [
        f"random={runs}",
        f"keyword={built['runs']['baseline']['keyword']}",
    ]

    return kwargs


def test_the_command_boundary_refuses_a_raw_os_error_by_the_typed_argument_or_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raw OS error that escapes every placed reader leaves no command as a traceback.

    The boundary under the command's name refuses it by the errno's kind: under the typed spelling
    of the argument whose resolved file the error names, and by the kind alone when the error
    names no argument's file; never by the error's own path or words.
    """

    root = tmp_path / "work"
    _, loop_root, loop = round_zero(FUNCTIONS, root)
    link = loop_root / "given-loop.json"
    link.symlink_to(loop)
    lines = {}
    for case, filename in (
        ("an argument's file", str(loop)),
        ("no file", "planted path"),
    ):

        def planted(_self: Frame, filename: str = filename) -> dict:
            raise OSError(errno.EACCES, "planted words", filename)

        monkeypatch.setattr(Frame, "statuses", planted)
        args = build_parser().parse_args(
            ["audit", "tune", "round", "rounds", "status", "--loop", str(link)]
        )
        lines[case] = exit_line(lambda args=args: args.run(args))
        monkeypatch.undo()

    assert lines == {
        "an argument's file": (
            "audit tune round rounds status: given-loop.json: Permission denied"
        ),
        "no file": "audit tune round rounds status: Permission denied",
    }
    for line in lines.values():
        clean(line, tmp_path)


def test_locks_name_a_units_file_under_a_folder_the_system_refuses_by_the_record_as_given(
    tmp_path: Path,
) -> None:
    """A units file the system refuses to look at is refused by the Runs record as given, the field and the errno's kind.

    Its name is over the system's length, a denial the kernel keeps for root too; the question
    whether it is a file is what the system refuses, and the stored name it names never reaches
    the line.
    """

    root = tmp_path / "work"
    built = world(root)
    folder = root / "units" / "locked"
    folder.mkdir()
    stored = runs_naming(
        built["runs"]["baseline"]["random"],
        units=str(folder / ("stored-" + "u" * 300 + ".jsonl")),
    )
    kwargs = locks_with(built, root, linked(stored, "given-runs.json"))

    with refused(
        FUNCTIONS, "locks", r"given-runs\.json: units: File name too long$"
    ) as refusal:
        FUNCTIONS.steps.locks(**kwargs)

    clean(str(refusal.value), tmp_path, "stored", "locked")


def test_every_hash_is_placed_a_planted_error_at_the_runs_hash_and_the_logs_second_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planted OS error at the hash of a Runs record through locks, and at the locked log's second read through rounds status, is said by the file's place and the errno's kind, never by the error's path or words."""

    root = tmp_path / "work"
    built, _, loop = frozen_and_locked(root)
    planting_in(monkeypatch, "runs.json", "sha256_of")
    with refused(FUNCTIONS, "locks", r"runs\.json: Permission denied$") as on_runs:
        FUNCTIONS.steps.locks(**locks_kwargs(root / "other", built))
    monkeypatch.undo()

    planting_in(monkeypatch, "rounds.jsonl", "sha256_of")
    with refused(
        FUNCTIONS, "rounds status", r"rounds\.jsonl: Permission denied$"
    ) as on_log:
        FUNCTIONS.steps.rounds_status(loop=loop)
    monkeypatch.undo()

    for refusal in (on_runs, on_log):
        clean(str(refusal.value), tmp_path)


def test_the_library_numbered_refusal_is_said_by_the_records_place_and_the_line(
    tmp_path: Path,
) -> None:
    """The library names a units or records file by its basename and the line; through the Runs record given, the line is said by the record's place, the field and the line number, the stored basename never."""

    root = tmp_path / "work"
    built = world(root)
    original = built["runs"]["baseline"]["random"]
    units = [
        json.loads(line)
        for line in built["units"]["random"].read_text(encoding="utf-8").splitlines()
    ]
    del units[0]["uuid"]
    stored_units = built["units"]["random"].with_name("stored-units.jsonl")
    stored_units.write_text(
        "".join(json.dumps(unit) + "\n" for unit in units), encoding="utf-8"
    )
    stored = runs_naming(original, units=str(stored_units))
    with refused(FUNCTIONS, "locks", r"given-runs\.json: units:1: ") as on_units:
        FUNCTIONS.steps.locks(
            **locks_with(built, root, linked(stored, "given-runs.json"))
        )

    record = json.loads(original.read_text(encoding="utf-8"))
    first = original.parent / record["records"][FIND][0]
    entries = first.read_text(encoding="utf-8").splitlines()
    entry = json.loads(entries[0])
    del entry["kind"]
    stored_audit = first.with_name("stored-audit.jsonl")
    stored_audit.write_text(
        "\n".join([json.dumps(entry), *entries[1:]]) + "\n", encoding="utf-8"
    )
    stored = runs_naming(
        original.with_name("other.json").with_name("runs.json"),
        records={
            **record["records"],
            FIND: [str(stored_audit), *record["records"][FIND][1:]],
        },
    )
    with refused(
        FUNCTIONS, "locks", r"given-records\.json: records\.find: entry 1:1: "
    ) as on_records:
        FUNCTIONS.steps.locks(
            **locks_with(built, root, linked(stored, "given-records.json"))
        )

    for refusal in (on_units, on_records):
        clean(str(refusal.value), tmp_path, "stored")


def test_a_planted_error_in_the_units_or_the_set_reader_is_said_by_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The units reader's and the question set reader's own OS error, raised on the read each makes itself, is refused by the place and the errno's kind, never by the words the error carries."""

    root = tmp_path / "work"
    built = world(root)
    stored_units = built["units"]["random"].with_name("stored-units.jsonl")
    shutil.copyfile(built["units"]["random"], stored_units)
    stored = runs_naming(built["runs"]["baseline"]["random"], units=str(stored_units))
    kwargs = locks_with(built, root, linked(stored, "given-runs.json"))
    planting_in(monkeypatch, "stored-units.jsonl", "read_units")
    with refused(
        FUNCTIONS, "locks", r"given-runs\.json: units: Permission denied$"
    ) as on_units:
        FUNCTIONS.steps.locks(**kwargs)
    monkeypatch.undo()

    planting_in(monkeypatch, "baseline.yaml", "read_set")
    with refused(FUNCTIONS, "locks", r"baseline\.yaml: Permission denied$") as on_set:
        FUNCTIONS.steps.locks(**locks_kwargs(root / "loop", built))
    monkeypatch.undo()

    for refusal in (on_units, on_set):
        clean(str(refusal.value), tmp_path, "stored")


def test_the_root_is_named_as_typed_through_the_parser(tmp_path: Path) -> None:
    """A --root typed as a link into a held-out folder is refused by the typed spelling, the place taken before the parser's resolution of it reaches a line."""

    root = tmp_path / "work"
    built = world(root)
    target = tmp_path / "val-stored" / "loop"
    target.mkdir(parents=True)
    link = tmp_path / "given-root"
    link.symlink_to(target)
    args = build_parser().parse_args(
        [
            "audit",
            "tune",
            "prepare",
            "locks",
            "--root",
            str(link),
            "--baseline",
            str(built["sets"]["baseline"][0]),
            "--tune",
            *pair(built["runs"]["baseline"]),
        ]
    )

    line = exit_line(lambda: args.run(args))

    assert line == (
        "audit tune prepare locks: given-root: sits under a Val or Sealed folder, which "
        "never reaches a proposer"
    )
    clean(line, tmp_path, "val-stored")


def test_the_records_and_counts_readers_own_os_error_is_said_by_the_place_and_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planted OS error whose words carry a path, raised on the records reader's own read and on the counts reader's, is refused by the Runs record as given, the entry's place and the errno's kind, never by the error's words."""

    root = tmp_path / "work"
    built = world(root)
    kwargs = locks_kwargs(root / "loop", built)
    planting_in(monkeypatch, "records.jsonl", "read_lines", PLANTED_PATH_WORDS)
    with refused(
        FUNCTIONS, "locks", r"runs\.json: records\.find: entry 1: Permission denied$"
    ) as on_records:
        FUNCTIONS.steps.locks(**kwargs)
    monkeypatch.undo()

    planting_in(monkeypatch, "counts.json", "run_beside", PLANTED_PATH_WORDS)
    with refused(
        FUNCTIONS,
        "locks",
        r"runs\.json: records\.find: entry 1: counts\.json: Permission denied$",
    ) as on_counts:
        FUNCTIONS.steps.locks(**kwargs)
    monkeypatch.undo()

    for refusal in (on_records, on_counts):
        clean(str(refusal.value), tmp_path, "stored")


def test_the_parser_refuses_a_loop_under_a_folder_the_system_will_not_search_by_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The parser's probe of --loop, a path the system refuses to look at, ends as the parser's refusal by the flag and the errno's kind, exit 2.

    The name is over the system's length, a denial the kernel keeps for root too; never a
    traceback or the path, since the flag stands for the typed path, as the house guard's
    refusals say one.
    """

    root = tmp_path / "work"
    _, loop_root, _ = round_zero(FUNCTIONS, root)
    unsearchable = loop_root / ("given-" + "l" * 300 + ".json")
    with pytest.raises(SystemExit) as caught:
        build_parser().parse_args(
            ["audit", "tune", "round", "rounds", "status", "--loop", str(unsearchable)]
        )
    error = capsys.readouterr().err

    assert caught.value.code == 2
    assert error.splitlines()[-1].endswith("argument --loop: File name too long")
    assert "Traceback" not in error
    clean(error, tmp_path)

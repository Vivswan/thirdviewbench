"""thirdviewbench root build and root check by phase: an input of sessions alone writes the sessions phase's files, the trajectory input adds the tasks tables and the splits beside them byte for byte.

The check, over hand-written store tiers, names the phase first and holds the near-duplicate
gate to a verdict in the sessions phase, naming the sessions the pairs drop in its report.
"""

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers.contracts import place_among
from helpers.root import (
    AXES,
    CHAT_SESSIONS,
    EMBEDDER,
    NEAR_FIRST,
    NEAR_WORDS,
    PROFILES,
    REWORDED,
    SIMILAR,
    SOURCE,
    SOURCE_YAML,
    SUBAGENT,
    TASK,
    TIER_BYTES,
    embedding,
    public_axes,
    rewritten_row,
    scratch_tiers,
    sessions_phase,
    two_tiers,
    with_embeddings,
    with_sessions,
)
from helpers.root import CHAT as CHAT_FOLDER
from helpers.root_build import (
    AGENT,
    CHAT,
    FIRST,
    SESSIONS,
    build,
    files_of,
    fresh,
    input_file,
    run,
    stats_of,
)

from thirdviewbench.contracts.build import BuildReport, CheckReport
from thirdviewbench.contracts.store import SessionRow, TierFile

# The hand-written public tier's agentic source, as a pair line labels a session.
AGENT_NAME = SOURCE.name

# The sessions phase's gate, as the check words a gap in it.
GATE = "the sessions phase runs the near-duplicate gate over a row per session"
NO_FILE = f"embeddings: no embeddings file under sources/: {GATE}, run root embed first"
NO_COSINE = (
    f"embeddings: pairs unchecked, no cosine given: {GATE}, pass --near-duplicate"
)
NO_ROWS = f"embeddings: no rows to pair: {GATE}, run root embed first"

# What the check says over the hand-written public tier taken back to the sessions phase, alone under its data folder, {root} the tier as given and {embeddings} the embeddings line.
SESSIONS_PHASE = [
    "phase: sessions, no tasks file under sources/ yet",
    "layout: sources 2, sessions 4, trajectories 0, profiles 4, calibration absent",
    "sessions: 4 session(s) under 2 source(s)",
    "trajectories: 0 trajectory(ies)",
    "continuations: skipped, no continuations file under sources/",
    "ignored: skipped, {root} is outside a git work tree, the profiles tier outside a git work tree",
    "overlap: skipped, no tier beside {root}",
    "{embeddings}",
    "tier: tier.yaml over trajectories 0, splits none, calibration not present here, embedder none, drafting none",
]

# What a case does to the built tier before the check.
type Prepare = Callable[[Path], None]

# A selection a sessions-only input may carry ahead of the trajectory input: the coding pillar's one trajectory from the agentic source.
SELECTION: dict[str, Any] = {
    "algorithm": "farthest_first",
    "cap": 0.5,
    "shares": [
        {
            "pillar": "coding",
            "target": 1,
            "sources": {AGENT: {"weight": 1.0, "chosen": 1}},
        }
    ],
    "queues": "0" * 64,
}

# The door a contradicting input is refused at, before the trajectory input as after it.
SAYS_OTHERWISE = (
    "tier.yaml says otherwise than the records' tier facts under the folder"
)


def sessions_only() -> list[dict[str, Any]]:
    """The committed records without their trajectory: the sessions phase's input."""

    records = fresh()
    for record in records:
        record["trajectory"] = None

    return records


def with_selection() -> list[dict[str, Any]]:
    """The committed records without their trajectory, their tier facts naming a selection: one split of the coding pillar over the agentic source, under a queues artifact of a hand-written hash."""

    records = sessions_only()
    for record in records:
        record["tier"]["selection"] = SELECTION

    return records


def with_split() -> list[dict[str, Any]]:
    """The committed records, the trajectory among them, with tier facts naming a dev split of it."""

    records = fresh()
    for record in records:
        record["tier"]["splits"] = {"dev": [SESSIONS[0]]}

    return records


def public_alone(tmp_path: Path) -> Path:
    """The hand-written public tier alone under its data folder, taken back to the sessions phase."""

    data = scratch_tiers(tmp_path)
    shutil.rmtree(data / "partner")
    shutil.rmtree(data / "personal")
    sessions_phase(data / "public")

    return data / "public"


def stores(root: Path) -> None:
    """A row per hand-written session under its source, each on its own axis."""

    public_axes(root, near_within=False)


def agent_store_alone(root: Path) -> None:
    """The agentic source's rows alone, the chat session without a row."""

    with_embeddings(
        [
            embedding(AGENT_NAME, TASK.session_sha256, AXES[0]),
            embedding(AGENT_NAME, SUBAGENT.session_sha256, AXES[1]),
            embedding(AGENT_NAME, SIMILAR.session_sha256, AXES[2]),
        ]
    )(root)


def empty_stores(root: Path) -> None:
    """Both embeddings files there with no row."""

    with_embeddings([])(root)
    with_embeddings([], CHAT_FOLDER)(root)


def nothing(root: Path) -> None:
    """No embeddings file at all."""

    del root


def report_at(path: Path) -> CheckReport:
    """The check report written at the path."""

    return CheckReport.model_validate_json(path.read_bytes())


def test_an_input_of_sessions_alone_then_the_trajectory_input_build_one_tier_byte_for_byte(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the sessions-only input writes tier.yaml, the source files, the sessions table and tier.yaml with the records' facts and no split.

    The trajectory input then adds the tasks table and the split tier.yaml takes as first said,
    every earlier file but tier.yaml byte and inode for byte as it was. The phase root check reads
    off a tier is pinned over the store's tiers in test_root_tiers.py and below.
    """

    code, out, err, report = build(
        tmp_path, input_file(tmp_path, sessions_only()), capsys
    )
    root = tmp_path / "data" / "public"
    before = files_of(root)
    stats = stats_of(root)
    declared = TierFile.model_validate(yaml.safe_load(before["tier.yaml"]))

    assert (code, err) == (0, [])
    assert out[:2] == [
        f"source 1 of 2: 3 session(s) written, 0 already present, 0 trajectory(ies) written, 0 rewritten, {report.sources[AGENT].bytes_written} byte(s)",
        f"source 2 of 2: 1 session(s) written, 0 already present, 0 trajectory(ies) written, 0 rewritten, {report.sources[CHAT].bytes_written} byte(s)",
    ]
    assert not [path for path in before if path.endswith("/tasks.parquet")]
    assert declared.splits == {}

    code, _, err, report = build(tmp_path, input_file(tmp_path, with_split()), capsys)
    after = files_of(root)
    kept = {path for path in before if path != "tier.yaml"}

    assert (code, err) == (0, [])
    assert {path: after[path] for path in kept} == {path: before[path] for path in kept}
    assert {path: stats_of(root)[path] for path in kept} == {
        path: stats[path] for path in kept
    }
    assert set(after) - set(before) == {f"sources/{AGENT}/tasks.parquet"}
    declared = TierFile.model_validate(yaml.safe_load(after["tier.yaml"]))
    assert declared.splits == {"dev": [SESSIONS[0]]}
    assert report.sources[AGENT].model_dump() == {
        "sessions_written": 0,
        "sessions_present": 3,
        "sessions_refused": 0,
        "trajectories_written": 1,
        "trajectories_rewritten": 0,
        "bytes_written": report.sources[AGENT].bytes_written,
    }


def test_a_tier_yaml_takes_its_splits_once_said_and_holds_the_next_input_to_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Once an input said tier.yaml's split, an input naming another split is refused against the file."""

    code, _, err, _ = build(tmp_path, input_file(tmp_path, with_split()), capsys)
    assert (code, err) == (0, [])

    other = with_split()
    for record in other:
        record["tier"]["splits"] = {"test": [SESSIONS[0]]}
    code, _, _, report = build(tmp_path, input_file(tmp_path, other), capsys)

    assert code == 1
    assert [(problem.name, problem.detail) for problem in report.problems] == [
        (
            "tier_disagrees",
            "tier.yaml says otherwise than the records' tier facts under the folder",
        )
    ]


def test_a_tier_yaml_whose_queues_fact_and_selection_name_two_artifacts_is_refused_in_the_contracts_words_in_both_orders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A queues fact and a selection naming two artifacts are refused in the contract's own words, whichever input brings which.

    What would drift silently: the writer said every tier.yaml refusal as a split naming a
    trajectory the input does not carry, so this pair, with no split at all, was diagnosed as
    a split. The second input is refused by position with the refused field and the contract's
    words, no digest in it, and tier.yaml stays as the first input wrote it.
    """

    detail = (
        "selection.queues: names another queues artifact than the tier's queues_sha256"
    )
    with_fact = sessions_only()
    for record in with_fact:
        record["tier"]["queues_sha256"] = "8" * 64

    for order, (first, second) in {
        "selection first": (with_selection(), with_fact),
        "fact first": (with_fact, with_selection()),
    }.items():
        root = tmp_path / order.replace(" ", "-")
        root.mkdir()
        tier_file = root / "data" / "public" / "tier.yaml"
        code, _, err, _ = build(root, input_file(root, first), capsys)
        assert (code, err) == (0, []), order
        written = tier_file.read_bytes()

        code, _, _, report = build(root, input_file(root, second), capsys)

        assert code == 1, order
        assert [
            (problem.line, problem.name, problem.detail) for problem in report.problems
        ] == [(1, "tier_disagrees", detail)], order
        assert b"7" * 64 not in detail.encode() and b"8" * 64 not in detail.encode()
        assert tier_file.read_bytes() == written, order


def test_a_tier_yaml_before_the_trajectory_input_keeps_an_earlier_inputs_drafting_and_selection_and_refuses_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: before the trajectory input a later sessions-only input carrying no drafting or selection emptied tier.yaml's, and one carrying others replaced them, so the file held whatever the last input said.

    An input saying nothing leaves the file as it is; one saying otherwise is refused by position
    through the tier_disagrees door, and nothing is rewritten; the file keeps what the first
    input said.
    """

    tier_file = tmp_path / "data" / "public" / "tier.yaml"
    code, _, err, _ = build(tmp_path, input_file(tmp_path, with_selection()), capsys)
    assert (code, err) == (0, [])
    written = tier_file.read_bytes()
    assert b"drafting:" in written and b"selection:" in written

    silent = sessions_only()
    for record in silent:
        del record["tier"]["drafting"]
    code, _, err, _ = build(tmp_path, input_file(tmp_path, silent), capsys)
    assert (code, err) == (0, [])
    assert tier_file.read_bytes() == written

    for field, changed in [
        (
            "drafting",
            {
                **silent[0]["tier"],
                "drafting": fresh()[0]["tier"]["drafting"]
                | {"embedder": "other-embedder"},
            },
        ),
        (
            "selection",
            {**with_selection()[0]["tier"], "selection": SELECTION | {"cap": 0.25}},
        ),
    ]:
        other = sessions_only()
        for record in other:
            record["tier"] = changed
        code, _, _, report = build(tmp_path, input_file(tmp_path, other), capsys)
        assert code == 1, field
        assert [
            (problem.line, problem.name, problem.detail) for problem in report.problems
        ] == [(1, "tier_disagrees", SAYS_OTHERWISE)], field
        assert tier_file.read_bytes() == written, field

    with_trajectories = fresh()
    for record in with_trajectories:
        record["tier"]["selection"] = SELECTION
    code, _, err, _ = build(tmp_path, input_file(tmp_path, with_trajectories), capsys)
    assert (code, err) == (0, [])
    written = yaml.safe_load(tier_file.read_bytes())
    assert written["selection"] == SELECTION
    assert written["drafting"] == fresh()[0]["tier"]["drafting"]


@pytest.mark.parametrize("name", ["dev", "test"])
@pytest.mark.parametrize(
    "carried",
    [sessions_only, with_split],
    ids=["sessions alone", "with the trajectory"],
)
def test_a_split_naming_no_trajectory_is_refused_by_the_contract_and_nothing_is_written(
    name: str,
    carried: Callable[[], list[dict[str, Any]]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a split with an empty list passed tier.yaml's rule, which reads the ids one by one, so a sessions-only input could persist a named split before the trajectory input and a later one replace it.

    The contract refuses a split naming no trajectory at the input's facts, every record by the
    key's place, and no folder is made.
    """

    records = carried()
    for record in records:
        record["tier"]["splits"] = {name: []}

    code, _, err, report = build(tmp_path, input_file(tmp_path, records), capsys)

    assert code == 1
    assert [(problem.line, problem.name) for problem in report.problems] == [
        (line, "not_a_record") for line in range(1, len(records) + 1)
    ]
    assert all(
        problem.detail.startswith(f"tier.splits {place_among({name: []}, name)}: ")
        and "at least 1 item" in problem.detail
        for problem in report.problems
    )
    assert (
        err[-1]
        == f"{len(records)} problem(s), nothing written under {tmp_path / 'data' / 'public'}"
    )
    assert not (tmp_path / "data" / "public").exists()


@pytest.mark.parametrize(
    ("prepare", "flags", "embeddings_line", "problems"),
    [
        (
            nothing,
            [],
            "embeddings: skipped, no embeddings file under sources/",
            [NO_FILE],
        ),
        (
            stores,
            [],
            "embeddings: 4 row(s) under 1 model(s) in 2 file(s), pairs unchecked, no cosine given",
            [NO_COSINE],
        ),
        (
            stores,
            ["--near-duplicate", "0.9"],
            "embeddings: 4 row(s) under 1 model(s) in 2 file(s), pairs checked above 0.9",
            [],
        ),
        (
            agent_store_alone,
            ["--near-duplicate", "0.9"],
            "embeddings: 3 row(s) under 1 model(s) in 1 file(s), pairs under model 1 of 1 unchecked, rows missing",
            [
                f"embeddings: {CHAT_FOLDER}: 1 session(s) without a row under model 1 of 1: sessions.parquet row(s) 1"
            ],
        ),
        (
            empty_stores,
            ["--near-duplicate", "0.9"],
            "embeddings: 0 row(s) under 0 model(s) in 2 file(s), no rows to pair",
            [NO_ROWS],
        ),
    ],
    ids=[
        "no embeddings file",
        "rows with no cosine",
        "rows and a cosine pass",
        "a session without a row, the cosine given",
        "stores with no row",
    ],
)
def test_the_sessions_phase_has_a_verdict_from_the_near_duplicate_gate_or_refuses(
    prepare: Prepare,
    flags: list[str],
    embeddings_line: str,
    problems: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a sessions-only root read as an accepted prefix.

    In the sessions phase the check refuses a root with no embeddings file, with rows but no
    cosine, with a session without a row (the flag supplies the cosine and skips nothing), or with
    no rows at all; a row per session with a cosine and no pair passes.
    """

    root = public_alone(tmp_path)
    prepare(root)
    expected = [
        line.format(root=root, embeddings=embeddings_line) for line in SESSIONS_PHASE
    ]
    trailer = [f"{len(problems)} problem(s) under {root}"] if problems else []

    assert run(["check", str(root), *flags], capsys) == (
        1 if problems else 0,
        expected,
        [*problems, *trailer],
    )


def test_a_root_of_profiles_alone_has_nothing_to_embed_so_its_missing_file_is_the_notice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the public tier's shape, profiles under the root and no sources/ folder, refused in the sessions phase for an embeddings file root embed has no source to write, or for a tier.yaml the first build writes with a source.

    The root is in the sessions phase, said first, its missing file is the notice and the check
    passes. The control: one source with one session row stored into the same root, tier.yaml
    beside it, and the same line is the sessions phase's problem again.
    """

    root = tmp_path / "store" / "data" / "public"
    root.mkdir(parents=True)
    shutil.copytree(PROFILES, tmp_path / "profiles" / "public")

    code, out, err = run(["check", str(root)], capsys)

    assert (code, err) == (0, [])
    assert out == [
        "phase: sessions, no tasks file under sources/ yet",
        "layout: sources 0, sessions 0, trajectories 0, profiles 4, calibration absent",
        "sessions: 0 session(s) under 0 source(s)",
        "trajectories: 0 trajectory(ies)",
        "continuations: skipped, no continuations file under sources/",
        f"ignored: skipped, {root} is outside a git work tree, the profiles tier outside a git work tree",
        f"overlap: skipped, no tier beside {root}",
        "embeddings: skipped, no embeddings file under sources/",
        "tier: skipped, tier.yaml missing or refused",
    ]

    (root / "tier.yaml").write_bytes(TIER_BYTES)
    (root / SOURCE).mkdir(parents=True)
    (root / SOURCE / "source.yaml").write_bytes(SOURCE_YAML)
    with_sessions([TASK])(root)
    code, out, err = run(["check", str(root)], capsys)

    assert (code, out[0], out[7], err) == (
        1,
        "phase: sessions, no tasks file under sources/ yet",
        "embeddings: skipped, no embeddings file under sources/",
        [NO_FILE, f"1 problem(s) under {root}"],
    )


def test_a_near_pair_is_refused_in_the_sessions_phase_and_the_report_names_the_dropped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: within the tier the later of a pair by row order is dropped; across tiers the public tier's session is kept whichever root the check ran over.

    The report lists each dropped session once with the pair, and the stderr line names the pair
    with its margin.
    """

    public, private = two_tiers(tmp_path)
    public_axes(public, near_within=True)
    with_embeddings([embedding(AGENT_NAME, REWORDED.session_sha256, NEAR_FIRST)])(
        private
    )
    public_report = tmp_path / "public.json"
    private_report = tmp_path / "private.json"

    code, out, err = run(
        [
            "check",
            str(public),
            "--near-duplicate",
            "0.9",
            "--report",
            str(public_report),
        ],
        capsys,
    )

    assert (code, out[0], out[7]) == (
        1,
        "phase: sessions, no tasks file under sources/ yet",
        "embeddings: 4 row(s) under 1 model(s) in 2 file(s), pairs checked above 0.9, against private under model 1 of 1 checked",
    )
    assert err == [
        f"embeddings: {SOURCE}/embeddings.parquet row 2 and {SOURCE}/embeddings.parquet row 3 are near duplicates under model 1 of 1: {NEAR_WORDS}",
        f"embeddings: {SOURCE}/embeddings.parquet row 1 and private:{SOURCE}/embeddings.parquet row 1 are near duplicates under model 1 of 1: {NEAR_WORDS}",
        f"2 problem(s) under {public}",
    ]
    report = report_at(public_report)
    assert (report.root, report.phase, report.near_duplicate) == (
        str(public),
        "sessions",
        0.9,
    )
    assert [
        (entry.session, entry.kept, entry.model, round(entry.cosine, 4))
        for entry in report.dropped
    ] == [
        (
            f"{AGENT_NAME}/{SIMILAR.session_sha256}",
            f"{AGENT_NAME}/{SUBAGENT.session_sha256}",
            EMBEDDER,
            0.9572,
        ),
        (
            f"private:{AGENT_NAME}/{REWORDED.session_sha256}",
            f"{AGENT_NAME}/{TASK.session_sha256}",
            EMBEDDER,
            0.9572,
        ),
    ]

    code, _, err = run(
        [
            "check",
            str(private),
            "--near-duplicate",
            "0.9",
            "--report",
            str(private_report),
        ],
        capsys,
    )

    assert (code, err) == (
        1,
        [
            f"embeddings: {SOURCE}/embeddings.parquet row 1 and public:{SOURCE}/embeddings.parquet row 1 are near duplicates under model 1 of 1: {NEAR_WORDS}",
            f"1 problem(s) under {private}",
        ],
    )
    assert [
        (entry.session, entry.kept) for entry in report_at(private_report).dropped
    ] == [
        (
            f"{AGENT_NAME}/{REWORDED.session_sha256}",
            f"public:{AGENT_NAME}/{TASK.session_sha256}",
        )
    ]


def test_the_complete_root_runs_both_phases_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a root with its trajectory is in the trajectories phase, named first, and runs the sessions phase's gates too, so a planted pair is refused there as well.

    Without an embeddings file tier.yaml records that no gate ran, and the check says the skip
    and passes.
    """

    root, _ = two_tiers(tmp_path, trajectories=True)
    public_axes(root, near_within=True)
    report_path = tmp_path / "check.json"

    code, out, err = run(
        ["check", str(root), "--near-duplicate", "0.9", "--report", str(report_path)],
        capsys,
    )

    assert (code, out[0], out[3], out[7]) == (
        1,
        "phase: trajectories, 1 tasks file(s) under sources/",
        "trajectories: 1 trajectory(ies)",
        "embeddings: 4 row(s) under 1 model(s) in 2 file(s), pairs checked above 0.9, against private unchecked: no embeddings file",
    )
    assert err == [
        f"embeddings: {SOURCE}/embeddings.parquet row 2 and {SOURCE}/embeddings.parquet row 3 are near duplicates under model 1 of 1: {NEAR_WORDS}",
        f"1 problem(s) under {root}",
    ]
    assert [
        (entry.session, entry.kept) for entry in report_at(report_path).dropped
    ] == [
        (
            f"{AGENT_NAME}/{SIMILAR.session_sha256}",
            f"{AGENT_NAME}/{SUBAGENT.session_sha256}",
        )
    ]

    for source in (SOURCE, CHAT_FOLDER):
        (root / source / "embeddings.parquet").unlink()
    code, out, err = run(["check", str(root), "--report", str(report_path)], capsys)

    assert (code, err, out[7]) == (
        0,
        [],
        "embeddings: skipped, no embeddings file under sources/",
    )
    assert report_at(report_path).model_dump() == {
        "root": str(root),
        "tier": root.name,
        "phase": "trajectories",
        "near_duplicate": None,
        "pairs_checked": False,
        "dropped": [],
    }


def test_a_check_report_under_the_tier_is_refused_before_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check's --report is held to the build's rule: a place under the tier, where the layout check would find it, is a usage error before any file is read."""

    root = scratch_tiers(tmp_path) / "public"

    code, out, err = run(
        ["check", str(root), "--report", str(root / "report.json")], capsys
    )

    assert (code, out) == (2, [])
    assert err[-1].endswith(
        f"--report: {root / 'report.json'} sits under the tier {root}"
    )


def test_the_report_and_the_refusal_carry_the_tier_and_the_report_path_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a Path made of the flag's text drops a leading ./, a doubled slash and a trailing slash, so the report's root, the check's lines and the refusals named a normalized spelling the operator never typed.

    All carry the text as given, two spaces in a folder's name included, and the report keeps
    the spelling.
    """

    public_alone(tmp_path)
    monkeypatch.chdir(tmp_path / "checkout")

    code, _, err = run(
        ["check", "./store/data/public/", "--report", "./store/data//public/r.json"],
        capsys,
    )

    assert code == 2
    assert err[-1].endswith(
        "--report: ./store/data//public/r.json sits under the tier ./store/data/public/"
    )

    code, out, err = run(
        ["check", "./store/data/public/", "--report", ".//check.json"], capsys
    )

    assert (code, err) == (1, [NO_FILE, "1 problem(s) under ./store/data/public/"])
    assert (
        report_at(tmp_path / "checkout" / "check.json").root == "./store/data/public/"
    )
    assert out[5:7] == [
        "ignored: skipped, ./store/data/public/ is outside a git work tree, the profiles tier outside a git work tree",
        "overlap: skipped, no tier beside ./store/data/public/",
    ]

    code, _, err = run(
        [
            "build",
            "./store/data//public/",
            "--from",
            str(FIRST),
            "--report",
            "./store/data//public/r.json",
        ],
        capsys,
    )

    assert code == 2
    assert err[-1].endswith(
        "--report: ./store/data//public/r.json sits under the tier ./store/data//public/"
    )

    shutil.copytree(
        tmp_path / "checkout" / "store" / "data", tmp_path / "checkout" / "two  words"
    )
    code, out, err = run(
        ["check", "./two  words//public", "--report", ".//spaced.json"], capsys
    )

    assert (code, err) == (1, [NO_FILE, "1 problem(s) under ./two  words//public"])
    assert out[5:7] == [
        "ignored: skipped, ./two  words//public is outside a git work tree, the profiles tier absent",
        "overlap: skipped, no tier beside ./two  words//public",
    ]
    assert (
        report_at(tmp_path / "checkout" / "spaced.json").root == "./two  words//public"
    )

    (tmp_path / "checkout" / "fresh  data").mkdir()
    built = tmp_path / "built.json"
    code, out, err = run(
        ["build", "./fresh  data//fresh", "--from", str(FIRST), "--report", str(built)],
        capsys,
    )

    assert (code, err, len(out)) == (0, [], 4)
    assert out[-1] == (
        "next: thirdviewbench root embed ./fresh  data//fresh, which fills each source's embeddings.parquet"
    )
    assert (
        BuildReport.model_validate_json(built.read_bytes()).out_dir
        == "./fresh  data//fresh"
    )


def test_a_turn_count_changed_under_its_row_is_a_layout_line_of_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a turns figure changed under its row's messages passing the check.

    The row's contract holds the count to the messages when the file is read, so the check names
    the row by its file and number and the field, and the rest of the file compares with nothing.
    """

    root = scratch_tiers(tmp_path) / "public"
    rewritten_row(CHAT_SESSIONS, SessionRow, 1, turns=3)(root)

    code, _, err = run(["check", str(root)], capsys)

    assert code == 1
    assert f"layout: {CHAT_SESSIONS}: row 1: turns: is not the messages' count" in err

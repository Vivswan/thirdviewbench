"""thirdviewbench root check over the hand-written tiers, what passes and the hashes: a clean tier, a session a sibling stores, calibration in the private and personal tiers, git, the folder hash, the drafting.

The problems are test_root_problems.py's and the walk and the layout test_root_layout.py's.
"""

import hashlib
import shutil
import subprocess
import traceback
from pathlib import Path

import pytest
import yaml
from helpers.contracts import CODING_SHARES, RESEARCH_SHARES, SELECTION
from helpers.root import (
    CHAT,
    CLEAN,
    CONTINUATIONS,
    PROFILES,
    SESSIONS,
    SIMILAR,
    SOURCE,
    SOURCE_YAML,
    TASK,
    TASKS,
    TIER_BYTES,
    TIER_YAML,
    TRAJECTORY,
    TRAJECTORY_PLACE,
    Mutation,
    apply,
    clean_lines,
    continued_over,
    run,
    scratch_tiers,
    with_sessions,
    with_trajectory,
)

import thirdviewbench.data.build.check.ignore as ignore_module
import thirdviewbench.data.build.check.readers as readers_module
import thirdviewbench.data.build.check.siblings as siblings_module
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import Source
from thirdviewbench.contracts.store import ModelScore, TaskRow, TierFile
from thirdviewbench.data.build.folder.hashes import (
    file_hash,
    folder_hash,
    session_id_of,
)
from thirdviewbench.readers.strict_yaml import StrictLoader
from thirdviewbench.workers import ROOT

# tier.yaml's drafting block, which the private tier's tier.yaml goes without, its trajectory having no model-drafted text.
TIER_DRAFTING = TIER_BYTES[
    TIER_BYTES.index(b"drafting:\n") : TIER_BYTES.index(b"continuations:\n")
]


# The clean tier line's drafting note, and tier.yaml's scorers block as written, with a pilot scorer beside the scorer and with a second scorer.
DRAFTED = "drafting over 4 model-drafted text(s)"


SCORERS = b"  scorers:\n    - decider-model\n"


PILOT_SCORER = SCORERS + b"  pilot_scorers:\n    - pilot-model\n"


TWO_SCORERS = b"  scorers:\n    - decider-model\n    - second-model\n"


# What a clean run of the test-time private tier says: a calibration folder present, which any tier but public may carry.
PRIVATE_CLEAN = [
    "phase: trajectories, 1 tasks file(s) under sources/",
    "layout: sources 1, sessions 1, trajectories 1, profiles 0, calibration present",
    "sessions: 1 session(s) under 1 source(s)",
    "trajectories: 1 trajectory(ies)",
    "continuations: skipped, no continuations file under sources/",
    "ignored: skipped, {root} is outside a git work tree, the profiles tier absent",
    "overlap: 1 session(s) against partner, public",
    "embeddings: skipped, no embeddings file under sources/",
    "tier: tier.yaml over trajectories 1, splits none, calibration matched, embedder none, drafting none",
]


# What a clean run of the committed personal tier says, calibration and all, its tier.yaml recording no calibration hash.
PERSONAL_CLEAN = [
    "phase: trajectories, 1 tasks file(s) under sources/",
    "layout: sources 1, sessions 1, trajectories 1, profiles 0, calibration present",
    "sessions: 1 session(s) under 1 source(s)",
    "trajectories: 1 trajectory(ies)",
    "continuations: skipped, no continuations file under sources/",
    "ignored: skipped, {root} is outside a git work tree, the profiles tier absent",
    "overlap: 1 session(s) against partner, public",
    "embeddings: skipped, no embeddings file under sources/",
    "tier: tier.yaml over trajectories 1, splits none, no calibration hash, embedder none, drafting none",
]


# The public tier's files outside sources/, which the ignore check holds to git's rules: tier.yaml; the profiles tier sits beside the store.
OUTSIDE_SOURCES = 1


# The personal tier's: tier.yaml and its two calibration files.
PERSONAL_OUTSIDE_SOURCES = 3


# The public profiles tier's files, which the ignore check holds to git's rules in their own work tree.
PROFILE_FILES = sum(1 for path in PROFILES.rglob("*") if path.is_file())


def with_drafting(row: TaskRow, scorers: bytes) -> Mutation:
    """The trajectory row rewritten, and tier.yaml's scorers block replaced."""

    assert SCORERS in TIER_BYTES

    def prepare(root: Path) -> None:
        with_trajectory(row)(root)
        (root / TIER_YAML).write_bytes(TIER_BYTES.replace(SCORERS, scorers))

    return prepare


def with_scores(scores: list[tuple[str, float]]) -> TaskRow:
    """The trajectory with query two's author scored by the entries given, in order."""

    queries = list(TRAJECTORY.queries)
    author = queries[1].author.model
    assert author is not None
    scored = author.model_copy(
        update={"scores": [ModelScore(scorer=s, score=v) for s, v in scores]}
    )
    queries[1] = queries[1].model_copy(
        update={"author": queries[1].author.model_copy(update={"model": scored})}
    )

    return TRAJECTORY.model_copy(update={"queries": queries})


def with_second_scorer(score: float) -> TaskRow:
    """The trajectory with second-model's 0.9 beside every decider-model score, and query two's own decider-model score set to `score`."""

    queries = []
    for place, query in enumerate(TRAJECTORY.queries):
        own = query.author.model
        if own is not None:
            decider = score if place == 1 else own.scores[0].score
            own = own.model_copy(
                update={
                    "scores": [
                        ModelScore(scorer="decider-model", score=decider),
                        ModelScore(scorer="second-model", score=0.9),
                    ]
                }
            )
        facts = [
            fact.model_copy(
                update={
                    "author": fact.author.model_copy(
                        update={
                            "model": fact.author.model.model_copy(
                                update={
                                    "scores": [
                                        *fact.author.model.scores,
                                        ModelScore(scorer="second-model", score=0.9),
                                    ]
                                }
                            )
                        }
                    )
                }
            )
            if fact.author.model is not None
            else fact
            for fact in query.facts
        ]
        queries.append(
            query.model_copy(
                update={
                    "author": query.author.model_copy(update={"model": own}),
                    "facts": facts,
                }
            )
        )

    return TRAJECTORY.model_copy(update={"queries": queries})


def private_tier(tiers: Path) -> Path:
    """The personal tier renamed private, its tier.yaml the public tier's without the drafting block, since its trajectory has no model-drafted text, with the calibration hash the public tier.yaml records."""

    private = tiers / "private"
    (tiers / "personal").rename(private)
    (private / TIER_YAML).write_bytes(TIER_BYTES.replace(TIER_DRAFTING, b""))

    return private


def test_a_clean_tier_passes_with_one_line_per_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The committed public tier, beside a personal tier sharing nothing with it, is the clean case: exit 0, nine lines on stdout, the phase first, nothing on stderr."""

    root = scratch_tiers(tmp_path) / "public"

    assert run([str(root)], capsys) == (0, clean_lines(root), [])


def test_a_session_a_sibling_tier_stores_is_named_with_every_place_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Personal storing a session the public tier holds, under the same id, is the leak the check exists for.

    A second row in personal under another source, the same id over the same content, joins the
    same line, in order: a checker by one file would name one place, this one by id names both. It
    counts without its source file, since the sibling's own check owns its orphans.
    """

    data = scratch_tiers(tmp_path, personal_shares=True)
    root = data / "public"
    other = Path("sources/other-source/sessions.parquet")
    with_sessions([SIMILAR.model_copy(update={"source": "other-source"})], other)(
        data / "personal"
    )

    assert run([str(root)], capsys) == (
        1,
        clean_lines(root),
        [
            f"overlap: {SESSIONS}: row 3: its session is also in personal at {SESSIONS}, row 1, {other}, row 1",
            f"1 problem(s) under {root}",
        ],
    )


def test_calibration_is_never_in_the_public_tier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A calibration folder under public passed once, git tracking it there. The public tier alone may not hold one, and any other tier may carry its own."""

    root = scratch_tiers(tmp_path) / "public"
    apply(root, {"calibration/labels.jsonl": b'{"id": 1, "label": "kept"}\n'})

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (
        1,
        ["layout: calibration/: not in the public tier", f"1 problem(s) under {root}"],
    )


def test_the_committed_personal_tier_passes_with_its_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tier that is not public may carry a calibration folder, and one whose tier.yaml records no hash says so and passes."""

    root = scratch_tiers(tmp_path) / "personal"

    assert run([str(root)], capsys) == (
        0,
        [line.format(root=root) for line in PERSONAL_CLEAN],
        [],
    )


@pytest.mark.parametrize(
    ("mutation", "code", "err"),
    [
        ({}, 0, []),
        (
            {"calibration/labels.jsonl": b'{"id": 1, "label": "kept"}\n'},
            1,
            [
                "tier: tier.yaml: calibration_sha256 differs from calibration/",
                "1 problem(s) under {root}",
            ],
        ),
    ],
    ids=["the recorded folder", "a folder with a changed file"],
)
def test_in_the_private_tier_the_calibration_hash_is_compared(
    mutation: Mutation,
    code: int,
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The public tier.yaml records the hash of the calibration folder, which another tier holds. There the folder is compared to it, matched as recorded and unmatched once a file changes."""

    root = private_tier(scratch_tiers(tmp_path))
    apply(root, mutation)

    expected = [line.format(root=root) for line in PRIVATE_CLEAN]
    if code != 0:
        expected[8] = expected[8].replace(
            "calibration matched", "calibration unmatched"
        )

    assert run([str(root)], capsys) == (
        code,
        expected,
        [line.format(root=root) for line in err],
    )


@pytest.mark.parametrize(
    ("removed", "lines"),
    [
        (
            ("../partner", "../personal"),
            [*CLEAN[:6], "overlap: skipped, no tier beside {root}", *CLEAN[7:]],
        ),
    ],
    ids=["no tier beside the root"],
)
def test_a_check_with_nothing_to_read_is_skipped_and_said(
    removed: tuple[str, ...],
    lines: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tier without a sibling passes, and the line says the check did not run, never that it found nothing."""

    root = scratch_tiers(tmp_path) / "public"
    for folder in removed:
        shutil.rmtree(root / folder)

    expected = [line.format(root=root) for line in lines]

    assert run([str(root)], capsys) == (0, expected, [])


def test_a_continuations_file_the_reader_refuses_is_counted_with_no_row_read_never_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tier whose only continuations file is damaged once read as holding none, the check skipped: the file is the layout's line, and the continuations line counts it among the files with no row read from it."""

    root = scratch_tiers(tmp_path) / "public"
    (root / CONTINUATIONS).write_bytes(b"PAR1 half of a file")

    code, out, err = run([str(root)], capsys)

    assert (code, out[4]) == (
        1,
        "continuations: 0 continuation(s) under 0 source(s) in 1 file(s), against the tier file's spec",
    )
    assert err == [
        f"layout: {CONTINUATIONS}: not a Parquet file the reader takes",
        f"1 problem(s) under {root}",
    ]


def test_a_sibling_sessions_file_the_system_refuses_ends_the_check_at_the_tiers_name_and_the_files_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OS error under a tier beside the root is placed as one under the root is: the line names the sibling tier, the file's tier-relative path and the errno's words, never the machine's path; once it was the bare error, its place lost."""

    root = scratch_tiers(tmp_path) / "public"
    reading = siblings_module.column_values

    def refusing_personal(path: Path, *rest: object) -> object:
        if "personal" in path.parts:
            raise PermissionError(13, "Permission denied", str(path))

        return reading(path, *rest)

    monkeypatch.setattr(siblings_module, "column_values", refusing_personal)

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (
        1,
        [f"root check: personal: {SOURCE}/sessions.parquet: Permission denied"],
    )
    assert str(tmp_path) not in "\n".join(err)


@pytest.mark.parametrize(
    ("tier", "name", "mutation", "code", "ignored_line", "err"),
    [
        (
            "personal",
            "personal",
            {"calibration/build/notes.jsonl": b"{}\n"},
            1,
            f"ignored: {PERSONAL_OUTSIDE_SOURCES + 1} file(s) outside sources/ against git's ignore rules, the profiles tier absent",
            [
                "ignored: calibration/build/notes.jsonl: ignored by a .gitignore of the work tree, line {build_rule}",
                "1 problem(s) under {root}",
            ],
        ),
        (
            "public",
            "public",
            {"profiles/build/base.yaml": b"reader: a builder\nconditions: []\n"},
            1,
            f"ignored: {OUTSIDE_SOURCES} file(s) outside sources/ against git's ignore rules, the profiles tier {PROFILE_FILES + 1} file(s) against git's ignore rules",
            [
                "ignored: profiles/build/base.yaml: ignored by a .gitignore of the work tree, line {build_rule}",
                "1 problem(s) under {root}",
            ],
        ),
        (
            "public",
            "public",
            {"calibration/foo.code-workspace": b"{}\n"},
            1,
            f"ignored: {OUTSIDE_SOURCES + 1} file(s) outside sources/ against git's ignore rules, the profiles tier {PROFILE_FILES} file(s) against git's ignore rules",
            [
                "layout: calibration/: not in the public tier",
                "1 problem(s) under {root}",
            ],
        ),
        (
            "public",
            "-foo",
            {},
            0,
            f"ignored: {OUTSIDE_SOURCES} file(s) outside sources/ against git's ignore rules, the profiles tier {PROFILE_FILES} file(s) against git's ignore rules",
            [],
        ),
    ],
    ids=[
        "a calibration folder the build/ rule takes",
        "a reader folder the build/ rule takes, in the profiles tier",
        "a calibration file a negated rule includes",
        "a root whose name starts with a dash",
    ],
)
def test_inside_the_work_tree_only_a_real_exclusion_is_named_with_its_rule(
    checkout: Path,
    tier: str,
    name: str,
    mutation: Mutation,
    code: int,
    ignored_line: str,
    err: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tracked tier would lose a calibration folder named build without a word, and its profiles tier a reader folder so named, where sources/ is the hub dataset's and git's rule over it is by design.

    A file the managed !*.code-workspace rule includes is no exclusion, so its only line is the
    layout's, and a root named -foo is a path to git, not a switch.

    The scratch folder sits in a checkout of its own under tmp_path, where this repository's rules
    reach, and goes with it; the tier sits two folders down, so its profiles tier resolves inside
    the checkout, beside the store as the check pairs them, and nothing of a case lands outside.
    """

    root = checkout / "tiers" / "data" / name
    scratch = scratch_tiers(checkout / "scratch")
    shutil.copytree(scratch / tier, root)
    profiles = scratch.parent.parent / "profiles" / tier
    if profiles.is_dir():
        shutil.copytree(profiles, checkout / "profiles" / name)
    shutil.rmtree(checkout / "scratch")
    apply(root, mutation)
    # The last rule of a name decides, so git names the last build/ line.
    rules = (checkout / ".gitignore").read_text(encoding="utf-8").splitlines()
    build_rule = max(number for number, rule in enumerate(rules, 1) if rule == "build/")

    outcome = run([str(root)], capsys)

    assert (outcome[0], outcome[1][5], outcome[2]) == (
        code,
        ignored_line,
        [line.format(root=root, build_rule=build_rule) for line in err],
    )


@pytest.mark.parametrize(
    ("below", "profiles_words"),
    [
        (Path("public"), "absent"),
        (Path("store") / "data" / "public", "ignored as a whole"),
    ],
    ids=["no profiles tier beside", "the profiles tier beside, ignored with it"],
)
def test_a_root_ignored_as_a_whole_skips_the_ignore_check(
    checkout: Path,
    below: Path,
    profiles_words: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An ignored tier loses nothing to a rule, so the check stands down and says so instead of naming every file; its profiles tier under the same rule stands down with it."""

    root = checkout / "build" / below
    scratch = scratch_tiers(checkout / "scratch")
    shutil.copytree(scratch / "public", root)
    if len(below.parts) > 1:
        shutil.copytree(
            scratch.parent.parent / "profiles" / "public",
            checkout / "build" / "profiles" / "public",
        )
    shutil.rmtree(checkout / "scratch")

    code, out, err = run([str(root)], capsys)

    assert (code, err) == (0, [])
    assert out[5] == (
        f"ignored: skipped, {root} is ignored as a whole, the profiles tier {profiles_words}"
    )


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("GIT_CONFIG_GLOBAL", "{config}"),
        ("GIT_DIR", "no-such-folder"),
    ],
    ids=["a broken global config", "a GIT_DIR naming no repository"],
)
def test_a_git_that_cannot_answer_is_a_problem_never_a_skip(
    checkout: Path,
    variable: str,
    value: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a broken config git fails before it can say whether the folder is a repository, and an explicit GIT_DIR that names none fails with its own wording, which names the config's path or the folder.

    Read as "outside a work tree" once each, both hid the build/ violation; each tree's problem
    says git's exit code alone, never its words, the profiles tier's by its role.
    """

    config = tmp_path / "config"
    config.write_text("[core\n", encoding="utf-8")
    monkeypatch.setenv(variable, value.format(config=config))

    root = checkout / "store" / "data" / "public"
    scratch = scratch_tiers(checkout / "scratch")
    shutil.copytree(scratch / "public", root)
    shutil.copytree(
        scratch.parent.parent / "profiles" / "public", checkout / "profiles" / "public"
    )
    shutil.rmtree(checkout / "scratch")

    code, out, err = run([str(root)], capsys)

    assert (code, out[5], err) == (
        1,
        "ignored: not measured, git could not answer, the profiles tier not measured, git could not answer",
        [
            "ignored: git could not answer: exit 128",
            "ignored: the profiles tier: git could not answer: exit 128",
            f"2 problem(s) under {root}",
        ],
    )


def test_a_stored_file_the_system_will_not_read_ends_the_check_at_its_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored file the system refuses ends the check on the file's place and the errno's words, exit 1, at the first contract file read through parsed, a source.yaml, never the machine's path."""

    root = scratch_tiers(tmp_path) / "public"

    def refusing_parse(*args: object) -> object:
        raise PermissionError(13, "Permission denied", str(args[0]))

    monkeypatch.setattr(readers_module, "parsed", refusing_parse)

    assert run([str(root)], capsys) == (
        1,
        [],
        [f"root check: {CHAT}/source.yaml: Permission denied"],
    )


@pytest.mark.parametrize("failing", ["rev-parse", "-q", "--stdin"])
def test_each_git_call_that_fails_is_the_same_problem(
    checkout: Path,
    failing: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whichever of the three git calls exits 128, the question was not answered: a problem with git's line, never a pass by fall-through."""

    git = ignore_module.git

    def failing_git(
        folder: Path, *args: str, stdin: str = ""
    ) -> subprocess.CompletedProcess[str]:
        if failing in args:
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", "fatal: stand-in failure\nmore\n"
            )

        return git(folder, *args, stdin=stdin)

    monkeypatch.setattr(ignore_module, "git", failing_git)

    root = checkout / "public"
    shutil.copytree(scratch_tiers(checkout / "scratch") / "public", root)
    shutil.rmtree(checkout / "scratch")

    code, out, err = run([str(root)], capsys)

    assert (code, out[5], err) == (
        1,
        "ignored: not measured, git could not answer, the profiles tier absent",
        [
            "ignored: git could not answer: exit 128",
            f"1 problem(s) under {root}",
        ],
    )


def test_the_contract_refuses_a_key_that_is_no_string() -> None:
    """A YAML !!binary key and the same text as a plain key are two keys to the loader and, under a lax str, one key keeping the last value. The loader refuses such a key, and the contract refuses it on its own."""

    declared = yaml.load(TIER_BYTES, Loader=StrictLoader)
    assert isinstance(declared, dict)
    sources = CODING_SHARES["sources"]
    assert isinstance(sources, dict)
    declared["selection"] = {
        **SELECTION,
        "shares": [
            {**CODING_SHARES, "sources": {b"example-swe": sources["example-swe"]}},
            RESEARCH_SHARES,
        ],
    }

    with pytest.raises(RefusalError) as refusal:
        TierFile.model_validate(declared)

    assert [(error["loc"], error["msg"]) for error in refusal.value.error.errors()] == [
        (
            ("selection", "shares", 0, "coding", "sources", "b'example-swe'", "[key]"),
            "Input should be a valid string",
        )
    ]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("store/data/public/sources/x/sessions.parquet", "unset"),
        ("store/data/public/sources/x/embeddings.parquet", "unset"),
        (
            "packages/bench/tests/data/root/store/data/public/sources/x/tasks.parquet",
            "unset",
        ),
        ("store/data/public/sources/x/source.yaml", "auto"),
        ("store/data/public/tier.yaml", "auto"),
    ],
    ids=[
        "a sessions table under the store",
        "an embeddings table under the store",
        "a tasks table under the test tiers",
        "a source's record stays text",
        "the tier's record stays text",
    ],
)
def test_a_table_is_stored_byte_for_byte(path: str, value: str) -> None:
    """A table is Parquet, and the fleet's text=auto converts CRLF to LF as a file is added to the index, so a table read as text would come back altered.

    The repository's own .gitattributes keeps every Parquet file binary; the records stay text.
    """

    answer = subprocess.run(
        ["git", "-C", str(ROOT), "check-attr", "text", "--", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert answer == f"{path}: text: {value}"


def test_file_hash_is_what_sha256sum_prints_and_a_session_id_the_whole_digest(
    tmp_path: Path,
) -> None:
    """The owner checks a recorded hash against sha256sum, so the file hash is the plain digest of the bytes, hex, nothing mixed in, and a session's id is the whole digest."""

    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")

    assert (
        file_hash(path)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert session_id_of(b"abc") == file_hash(path)


def write_all(folder: Path, files: dict[str, bytes]) -> Path:
    """The folder with each file written under it."""

    for relative, content in files.items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    return folder


def test_folder_hash_feeds_path_length_and_bytes_per_file_in_path_order(
    tmp_path: Path,
) -> None:
    """The calibration hash is recomputed by hand: per file in POSIX-path order, the path, NUL, the byte length, NUL, the bytes.

    Sorting by path parts would put a/c.txt before a.txt, and without the length the two files a: 1, b: 2
    and the one file a: 1b, NUL, 2 fed one stream.
    """

    folder = write_all(
        tmp_path / "calibration",
        {"b.txt": b"three", "a/c.txt": b"two", "a.txt": b"one"},
    )
    by_hand = hashlib.sha256(
        b"a.txt\x003\x00one" + b"a/c.txt\x003\x00two" + b"b.txt\x005\x00three"
    ).hexdigest()

    assert (
        folder_hash(folder, [Path("b.txt"), Path("a/c.txt"), Path("a.txt")]) == by_hand
    )

    two_files = write_all(tmp_path / "two", {"a": b"1", "b": b"2"})
    one_file = write_all(tmp_path / "one", {"a": b"1b\x002"})

    assert folder_hash(two_files, [Path("a"), Path("b")]) != folder_hash(
        one_file, [Path("a")]
    )


def test_a_source_file_the_contract_refuses_chains_no_input_into_the_traceback(
    tmp_path: Path,
) -> None:
    """parsed_record reads a source file through its forward and re-says the refusal over the file as written: a planted value in the file stands in no line of the formatted traceback.

    The traceback once carried pydantic's report as the cause, its input_value among it.
    """

    planted = "/example/planted-name"
    path = tmp_path / "source.yaml"
    path.write_bytes(
        SOURCE_YAML.replace(b"family: cli\n", f"family: {planted}\n".encode())
    )
    assert planted.encode() in path.read_bytes()

    with pytest.raises(RefusalError) as refused:
        readers_module.parsed_record(path, Source)

    said = "".join(traceback.format_exception(refused.value))
    assert str(refused.value).startswith("coding.family: Input should be ")
    assert planted not in said
    assert "input_value" not in said


@pytest.mark.parametrize(
    ("mutation", "tier_line", "lines"),
    [
        (
            with_drafting(
                with_scores([("decider-model", 0.91), ("pilot-model", 0.2)]),
                PILOT_SCORER,
            ),
            CLEAN[8],
            [],
        ),
        (with_drafting(with_second_scorer(0.7), TWO_SCORERS), CLEAN[8], []),
        (
            with_drafting(with_second_scorer(0.5), TWO_SCORERS),
            CLEAN[8].replace(DRAFTED, "drafting unmatched"),
            [
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.author.scores mean over the drafting's scorers is under its score floor"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(TIER_DRAFTING, b"")},
            CLEAN[8].replace(DRAFTED, "drafting unmatched"),
            [
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.author is a model's and the file has no drafting",
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.facts.0.author is a model's and the file has no drafting",
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.facts.1.author is a model's and the file has no drafting",
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.facts.2.author is a model's and the file has no drafting",
            ],
        ),
        (
            continued_over(
                [TRAJECTORY.model_copy(update={"queries": TRAJECTORY.queries[:1]})]
            ),
            CLEAN[8].replace(DRAFTED, "drafting over 0 model-drafted text(s)"),
            [],
        ),
    ],
    ids=[
        "a pilot scorer's score under the floor, which decided nothing",
        "two scorers, one under the floor and the mean above it",
        "two scorers whose mean is under the floor",
        "a tier.yaml with model-drafted text and no drafting",
        "a tier.yaml with drafting over a trajectory with no model-drafted text, the run's record",
    ],
)
def test_the_drafting_is_compared_with_the_model_authors_of_the_task_rows(
    mutation: Mutation,
    tier_line: str,
    lines: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """tier.yaml's drafting is held to the model authors of the tier's trajectory rows, and the covered line says how it stands.

    A text's model at its effort is a drafter, its scores keys are scorers or pilot scorers, the
    mean over the scorers, the one score the selection read, is at the floor or above, and a
    model-drafted text has the block. A pilot scorer's score decided nothing and may sit under the
    floor; the block is the run's record, which the build writes ahead of any trajectory and keeps
    over a trajectory with no model-drafted text, so it stands with nothing to compare.
    """

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)
    expected = [*clean_lines(root)[:8], tier_line]
    err = [*lines, f"{len(lines)} problem(s) under {root}"] if lines else []

    assert run([str(root)], capsys) == (1 if lines else 0, expected, err)


def test_a_split_naming_the_tasks_trajectory_is_covered_by_the_tier_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """tier.yaml's splits are held to the task rows: a dev split naming the task's session is covered, the tier line counting it, and the check passes; an entry naming no row is test_root_problems.py's."""

    root = scratch_tiers(tmp_path) / "public"
    split = f"splits:\n  dev:\n    - {TASK.session_sha256}\n".encode()
    apply(root, {str(TIER_YAML): TIER_BYTES + split})

    expected = clean_lines(root)
    expected[8] = expected[8].replace("splits none", "splits over 1 trajectory(ies)")

    assert run([str(root)], capsys) == (0, expected, [])


def test_a_tiers_drafting_stands_ahead_of_any_trajectory_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """tier.yaml's drafting is the run's record, written ahead of any trajectory: a tier holding the drafting and no tasks file is in the sessions phase, and the tier line says so, no problem of it.

    The drafting stands ahead of any trajectory. The sessions phase wants the pair check's
    verdict, so its embeddings lines are the only problems such a tier has.
    """

    root = scratch_tiers(tmp_path) / "public"
    apply(root, {str(TASKS): None, str(CONTINUATIONS): None})

    code, out, err = run([str(root)], capsys)

    assert out[0] == "phase: sessions, no tasks file under sources/ yet"
    assert out[-1] == (
        "tier: tier.yaml over trajectories 0, splits none, calibration not present here, "
        "embedder none, drafting ahead of any trajectory"
    )
    assert code == 1
    assert all(line.startswith("embeddings: ") for line in err[:-1])

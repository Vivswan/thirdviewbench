"""thirdviewbench root check over the hand-written tiers under tests/data/root, and the hashes it compares."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import thirdviewbench.root.check as check_module
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import Release
from thirdviewbench.root.check import StrictLoader
from thirdviewbench.root.hashes import file_hash, folder_hash
from thirdviewbench.workers import ROOT

DATA = ROOT / "tests" / "data" / "root"
PUBLIC = DATA / "public"
SOURCE = Path("sources/example-source")
TRAJECTORY = SOURCE / "trajectories" / "t-0001"
RELEASE = Path("releases/dev-0001.yaml")
POOL = Path("haystack/pool-0001.jsonl")

# personal's copy of the haystack session: the one overlap the committed tiers hold.
SHARED = Path("sources/example-source/trajectories/t-0002/session.jsonl")

TASK_BYTES = (PUBLIC / TRAJECTORY / "task.json").read_bytes()
SESSION_BYTES = (PUBLIC / TRAJECTORY / "session.jsonl").read_bytes()
SESSION_LINE = (
    b"  t-0001: " + file_hash(PUBLIC / TRAJECTORY / "session.jsonl").encode() + b"\n"
)
RELEASE_BYTES = (PUBLIC / RELEASE).read_bytes()
POOL_BYTES = (PUBLIC / POOL).read_bytes()

# The release's rewordings block, as written, for the cases that replace it.
REWORDINGS = (
    b"rewordings:\n"
    b"  plain:\n"
    b"    - Answer with file names only, one per line.\n"
    b"    - File names alone, each on its own line.\n"
)

# What a clean run of the public tier says, outside a git work tree, with {root} the path as given.
CLEAN = [
    "layout: sources 1, trajectories 1, linked 1, haystack 1, profiles 1, releases 1, calibration absent",
    "ignored: skipped, {root} is outside a git work tree",
    "overlap: 3 session(s) against personal",
    "release: dev-0001 over trajectories 1, rewordings 2 for 1 profile(s), profile matched, calibration not present here",
]

# The same run with a second release file, dev-0002, named by --release.
TWO_RELEASES = [
    CLEAN[0].replace("releases 1", "releases 2"),
    *CLEAN[1:3],
    CLEAN[3]
    .replace("dev-0001", "dev-0002")
    .replace("rewordings 2 for 1 profile(s)", "rewordings 0 for 0 profile(s)"),
]

# What a clean run of a private tier says: the personal tier under the one name calibration/ may sit under.
PRIVATE_CLEAN = [
    "layout: sources 1, trajectories 1, linked 0, haystack 0, profiles 0, releases 1, calibration present",
    "ignored: skipped, {root} is outside a git work tree",
    "overlap: 1 session(s) against public",
    "release: dev-0001 over trajectories 1, rewordings 2 for 1 profile(s), profile not present here, calibration matched",
]

# A trajectory folder named build: inside the layout, and under the managed build/ ignore rule.
BUILD = SOURCE / "trajectories" / "build"

# An anchored mapping giving trajectories twice, for a release that merges it in with <<.
MERGE_PREFIX = (
    b"base: &base\n  trajectories:\n    t-0009: "
    + b"0" * 64
    + b"\n  trajectories: {}\n"
)

type Mutation = dict[str, bytes | None]


def scratch_tiers(tmp_path: Path) -> Path:
    """A scratch copy of the hand-written tiers under one data/ folder, personal's copy of the haystack session reworded, so public starts clean."""

    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    (data / "personal" / SHARED).write_bytes(
        POOL_BYTES.replace(b"feat/example", b"feat/other")
    )

    return data


def private_tier(tiers: Path) -> Path:
    """The personal tier moved to private, since a tests/data/root/private could never be committed, with a release file over its trajectory and the calibration the public release records."""

    private = tiers / "private"
    (tiers / "personal").rename(private)
    assert SESSION_LINE in RELEASE_BYTES
    own_line = b"  t-0002: " + file_hash(private / SHARED).encode() + b"\n"
    (private / "releases").mkdir()
    (private / "releases" / "dev-0001.yaml").write_bytes(
        RELEASE_BYTES.replace(SESSION_LINE, own_line)
    )

    return private


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The command over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(["root", "check", *argv])
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()


def clean_lines(root: Path) -> list[str]:
    """CLEAN with the root filled in."""

    return [line.format(root=root) for line in CLEAN]


def apply(root: Path, mutation: Mutation) -> None:
    """Write or remove each path of the mutation under the root."""

    for relative, content in mutation.items():
        path = root / relative
        if content is None:
            path.unlink()
            continue

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


@contextmanager
def unreadable(folder: Path) -> Iterator[None]:
    """The folder with no permission bits while the block runs, restored after, so the temporary tree can be removed."""

    folder.chmod(0)
    try:
        yield
    finally:
        folder.chmod(0o755)


def test_a_clean_tier_passes_with_one_line_per_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The committed public tier, beside a personal tier sharing nothing with it, is the clean case: exit 0, four lines on stdout, nothing on stderr."""

    root = scratch_tiers(tmp_path) / "public"

    assert run([str(root)], capsys) == (0, clean_lines(root), [])


def test_a_session_a_sibling_tier_holds_is_named_with_every_path_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As committed, public's haystack holds personal's trajectory session byte for byte, the leak the check exists for. A second copy in personal joins the same line, in order, instead of one copy hiding the other."""

    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    root = data / "public"
    apply(data / "personal", {"haystack/copy.jsonl": POOL_BYTES})

    assert run([str(root)], capsys) == (
        1,
        clean_lines(root),
        [
            f"overlap: {POOL}: also in personal at haystack/copy.jsonl, {SHARED}",
            f"1 problem(s) under {root}",
        ],
    )


@pytest.mark.parametrize(
    ("mutation", "lines"),
    [
        ({"notes.txt": b"hi\n"}, ["layout: notes.txt: not in the layout"]),
        (
            {f"{SOURCE}/trajectories/t-0003/task.json": TASK_BYTES},
            [f"layout: {SOURCE}/trajectories/t-0003: no session.jsonl"],
        ),
        ({f"{TRAJECTORY}/task.json": None}, [f"layout: {TRAJECTORY}: no task.json"]),
        (
            {
                "sources/a-source/trajectories/t-0001/session.jsonl": b"{}\n",
                "sources/a-source/trajectories/t-0001/task.json": TASK_BYTES,
            },
            [f"layout: {TRAJECTORY}: id t-0001 also under sources/a-source"],
        ),
        (
            {f"{SOURCE}/source.yaml": b"setting: a terminal\n"},
            [f"layout: {SOURCE}/source.yaml: upstream_url: Field required"],
        ),
        (
            {f"{TRAJECTORY}/task.json": b"{"},
            [
                f"layout: {TRAJECTORY}/task.json: Invalid JSON: EOF while parsing an object at line 1 column 1"
            ],
        ),
        (
            {str(RELEASE): b"a: b: c\n"},
            [
                f"layout: {RELEASE}: YAML: mapping values are not allowed here at line 1, column 5"
            ],
        ),
        (
            {
                str(RELEASE): RELEASE_BYTES.replace(
                    b"name: dev-0001", b"name: 2026-02-30"
                )
            },
            [
                f"layout: {RELEASE}: YAML: a constructor refused a value: day is out of range for month"
            ],
        ),
        (
            {str(RELEASE): b"name: \xff\n"},
            [
                f'layout: {RELEASE}: YAML: unacceptable character #x00ff: invalid start byte in "<byte string>", position 6'
            ],
        ),
        (
            {str(RELEASE): b"name: a\x00b\n"},
            [
                f'layout: {RELEASE}: YAML: unacceptable character #x0000: special characters are not allowed in "<byte string>", position 7'
            ],
        ),
        (
            {
                str(RELEASE): RELEASE_BYTES
                + b"trajectories:\n  t-0009: "
                + b"0" * 64
                + b"\n"
            },
            [
                f"layout: {RELEASE}: YAML: the key trajectories is given twice at line {RELEASE_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"seed: 7", b"seed: true")},
            [f"layout: {RELEASE}: seed: Input should be a valid integer"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"row_kind: dev", b"row_kind: test")},
            [
                f"layout: {RELEASE}: row_kind: Input should be 'dev', 'ranked' or 'unranked'"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(REWORDINGS, b"rewordings: 2\n")},
            [f"layout: {RELEASE}: rewordings: Input should be a valid dictionary"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"name: dev-0001", b"name: dev-0002")},
            [f"layout: {RELEASE}: name dev-0002 differs from the file name"],
        ),
        (
            {"profiles/reader/plain.yaml": b"- plain\n"},
            [
                "layout: profiles/reader/plain.yaml: Input should be a valid dictionary",
                "release: dev-0001: profile hash matches no file under profiles/",
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"t-0001:", b"t-0009:")},
            ["release: dev-0001: trajectory t-0009 is not in this root"],
        ),
        (
            {f"{TRAJECTORY}/session.jsonl": SESSION_BYTES + b"\n"},
            [
                "release: dev-0001: trajectory t-0001 hash differs from its session.jsonl"
            ],
        ),
        (
            {"profiles/reader/plain.yaml": b"reader: plain\nrule: anything goes\n"},
            ["release: dev-0001: profile hash matches no file under profiles/"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"  plain:\n", b"  fancy:\n")},
            [
                "release: dev-0001: rewordings name the profile fancy, which no file under profiles/ carries"
            ],
        ),
        (
            {str(RELEASE): MERGE_PREFIX + RELEASE_BYTES + b"<<: *base\n"},
            [
                f"layout: {RELEASE}: YAML: the merge key << is not allowed at line {(MERGE_PREFIX + RELEASE_BYTES).count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES + b"<<: {}\n<<: {}\n"},
            [
                f"layout: {RELEASE}: YAML: the merge key << is not allowed at line {RELEASE_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(RELEASE): b"!!map [x]\n"},
            [
                f"layout: {RELEASE}: YAML: expected a mapping node, but found sequence at line 1, column 1"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"seed: 7", b'seed: !!int ""')},
            [
                f"layout: {RELEASE}: YAML: a constructor refused a value: string index out of range"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"seed: 7", b"seed: !!timestamp bad")},
            [
                f"layout: {RELEASE}: YAML: a constructor refused a value: 'NoneType' object has no attribute 'groupdict'"
            ],
        ),
        (
            {
                str(RELEASE): RELEASE_BYTES.replace(
                    REWORDINGS,
                    b"rewordings:\n  plain: !!set {first: null, second: null}\n",
                )
            },
            [f"layout: {RELEASE}: rewordings.plain: Input should be a valid list"],
        ),
        (
            {
                str(RELEASE): RELEASE_BYTES.replace(
                    b"name: dev-0001\n", b"name: |\n  dev-0001\n  more\n"
                )
            },
            [f"layout: {RELEASE}: name dev-0001 more differs from the file name"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES + b'"a\\nb": 1\n'},
            [f"layout: {RELEASE}: a b: Extra inputs are not permitted"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES + b"=: a\n"},
            [
                f"layout: {RELEASE}: YAML: a mapping key must be a plain string at line {RELEASE_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES + b"? [a, b]\n: 1\n"},
            [
                f"layout: {RELEASE}: YAML: a mapping key must be a plain string at line {RELEASE_BYTES.count(b'\n') + 1}, column 3"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"seed: 7", b"seed: !!bool maybe")},
            [f"layout: {RELEASE}: YAML: a constructor refused a value: 'maybe'"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"seed: 7", b"seed: !!bool 0")},
            [f"layout: {RELEASE}: YAML: a constructor refused a value: '0'"],
        ),
        (
            {
                str(RELEASE): RELEASE_BYTES.replace(
                    b"  t-0001:", b"  !!binary dC0wMDAx:"
                )
            },
            [
                f"layout: {RELEASE}: YAML: a mapping key must be a plain string at line 5, column 3"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES + b"true: 1\nTrue: 2\n"},
            [
                f"layout: {RELEASE}: YAML: a mapping key must be a plain string at line {RELEASE_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {"profiles/surprise/plain.yaml": b"reader: surprise\n"},
            [
                "release: dev-0001: rewordings name the profile plain, which 2 files under profiles/ carry: profiles/reader/plain.yaml, profiles/surprise/plain.yaml"
            ],
        ),
    ],
    ids=[
        "a child outside the layout",
        "a trajectory without session.jsonl",
        "a trajectory without task.json",
        "a trajectory id under two sources",
        "a source.yaml missing a field",
        "a task.json that is not JSON",
        "a release that is not YAML",
        "a release with an impossible date",
        "a release that is not UTF-8",
        "a release with a NUL",
        "a release giving a key twice",
        "a release whose seed is a boolean",
        "a release with another row kind",
        "a release whose rewordings are a count",
        "a release named unlike its file",
        "a profile that is no mapping",
        "a release naming a trajectory not here",
        "a release whose session hash is stale",
        "a release whose profile hash matches no file",
        "a release rewording a profile not here",
        "a release merging an anchored mapping",
        "a release with two merge keys",
        "a release tagged a map over a sequence",
        "a release whose seed is an empty tagged int",
        "a release with a bad tagged timestamp",
        "a release whose rewordings are a set",
        "a release whose name spans lines",
        "a release with a key spanning lines",
        "a release with the value key",
        "a release with a sequence as a key",
        "a release whose seed is a tagged bool of other text",
        "a release whose seed is a tagged bool of a digit",
        "a release with a tagged binary key",
        "a release with two spellings of a bool key",
        "a release rewording a profile two kinds carry",
    ],
)
def test_each_problem_is_one_stderr_line_and_the_count_closes(
    mutation: Mutation,
    lines: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One change to the clean tier, the exact line it earns, and exit 1. A line that drifted, or a crash in place of one, would leave the reader guessing which file to fix."""

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (1, [*lines, f"{len(lines)} problem(s) under {root}"])


def test_every_symlink_is_a_layout_problem_and_none_is_followed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A symlinked releases/ holding a malformed release file, a link to a session, and a link to nothing are each named, and the release file behind the link is neither chosen nor read."""

    root = scratch_tiers(tmp_path) / "public"
    elsewhere = tmp_path / "elsewhere"
    shutil.move(root / "releases", elsewhere)
    (elsewhere / "dev-0001.yaml").write_bytes(b"a: b: c\n")
    (root / "releases").symlink_to(elsewhere)
    (root / "haystack" / "link.jsonl").symlink_to(root / POOL)
    (root / "haystack" / "broken.jsonl").symlink_to(root / "haystack" / "missing.jsonl")

    expected = clean_lines(root)
    expected[0] = expected[0].replace("releases 1", "releases 0")
    expected[3] = "release: skipped, no release file under releases/"

    assert run([str(root)], capsys) == (
        1,
        expected,
        [
            "layout: haystack/broken.jsonl: a symlink, which a tier never holds",
            "layout: haystack/link.jsonl: a symlink, which a tier never holds",
            "layout: releases: a symlink, which a tier never holds",
            f"3 problem(s) under {root}",
        ],
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_folder_the_walk_cannot_list_ends_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With listing personal's trajectories refused, the committed overlap read as clean once. An unreadable folder, in a sibling too, ends the run with the error, exit 1."""

    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    sources = data / "personal" / "sources"

    with unreadable(sources):
        code, _, err = run([str(data / "public")], capsys)

    assert (code, err) == (
        1,
        [f"root check: [Errno 13] Permission denied: '{sources}'"],
    )


def test_a_walk_whose_error_callback_fires_ends_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same guard where the test runs as root: the callback the walk gets raises what it is given, so a listing error can never be swallowed into an empty tree."""

    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    personal = data / "personal"
    walk = Path.walk

    def walk_refusing_personal(
        self: Path,
        *args: object,
        on_error: Callable[[OSError], object] | None = None,
        **kwargs: object,
    ) -> Iterator[tuple[Path, list[str], list[str]]]:
        if self == personal and on_error is not None:
            on_error(
                PermissionError(13, "Permission denied", str(personal / "sources"))
            )

        return walk(self, *args, on_error=on_error, **kwargs)

    monkeypatch.setattr(Path, "walk", walk_refusing_personal)

    code, _, err = run([str(data / "public")], capsys)

    assert (code, err) == (
        1,
        [f"root check: [Errno 13] Permission denied: '{personal / 'sources'}'"],
    )


@pytest.mark.parametrize(
    ("tier", "mutation"),
    [
        ("public", {"calibration/labels.jsonl": b'{"id": 1, "label": "kept"}\n'}),
        ("personal", {}),
    ],
    ids=["a calibration folder in public", "the committed personal tier"],
)
def test_calibration_belongs_to_the_private_tier_alone(
    tier: str,
    mutation: Mutation,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The owner stores the calibration once, in data/private/. A copy under another tier passed once, git tracking it in public, so any other tier's calibration/ is a layout problem."""

    root = scratch_tiers(tmp_path) / tier
    apply(root, mutation)

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (
        1,
        [
            "layout: calibration/: belongs to data/private/ alone",
            f"1 problem(s) under {root}",
        ],
    )


@pytest.mark.parametrize(
    ("mutation", "code", "err"),
    [
        ({}, 0, []),
        (
            {"calibration/labels.jsonl": b'{"id": 1, "label": "kept"}\n'},
            1,
            [
                "release: dev-0001: calibration hash differs from calibration/",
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
    """The public release records the hash of the calibration folder, which lives in private. There the folder is compared to it, matched as recorded and unmatched once a file changes."""

    root = private_tier(scratch_tiers(tmp_path))
    apply(root, mutation)

    expected = [line.format(root=root) for line in PRIVATE_CLEAN]
    if code != 0:
        expected[3] = expected[3].replace(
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
            "releases",
            [
                CLEAN[0].replace("releases 1", "releases 0"),
                *CLEAN[1:3],
                "release: skipped, no release file under releases/",
            ],
        ),
        (
            "../personal",
            [*CLEAN[:2], "overlap: skipped, no tier beside {root}", CLEAN[3]],
        ),
    ],
    ids=["no releases folder", "no tier beside the root"],
)
def test_a_check_with_nothing_to_read_is_skipped_and_said(
    removed: str,
    lines: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tier without releases/ or without a sibling passes, and the line says the check did not run, never that it found nothing."""

    root = scratch_tiers(tmp_path) / "public"
    shutil.rmtree(root / removed)

    expected = [line.format(root=root) for line in lines]

    assert run([str(root)], capsys) == (0, expected, [])


@pytest.mark.parametrize(
    ("second", "flags", "code", "out", "err"),
    [
        (False, ["--release", "dev-0001"], 0, CLEAN, []),
        (True, ["--release", "dev-0002"], 0, TWO_RELEASES, []),
        (
            True,
            [],
            2,
            [],
            ["root check: releases/ holds dev-0001, dev-0002: pass --release"],
        ),
        (
            False,
            ["--release", "nope"],
            2,
            [],
            ["root check: --release nope: no file releases/nope.yaml under {root}"],
        ),
    ],
    ids=[
        "one file, named",
        "two files, named",
        "two files, none named",
        "a name with no file",
    ],
)
def test_the_release_is_implied_by_one_file_and_asked_for_among_several(
    second: bool,
    flags: list[str],
    code: int,
    out: list[str],
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tier with one release file needs no flag, two need --release, and a name with no file is a usage error: exit 2 with no check reported. The second release file reworded nothing, the empty mapping."""

    root = scratch_tiers(tmp_path) / "public"
    if second:
        assert REWORDINGS in RELEASE_BYTES
        (root / "releases" / "dev-0002.yaml").write_bytes(
            RELEASE_BYTES.replace(b"name: dev-0001", b"name: dev-0002").replace(
                REWORDINGS, b"rewordings: {}\n"
            )
        )

    assert run([str(root), *flags], capsys) == (
        code,
        [line.format(root=root) for line in out],
        [line.format(root=root) for line in err],
    )


@pytest.mark.parametrize(
    ("name", "mutation", "code", "ignored_line", "err"),
    [
        (
            "public",
            {f"{BUILD}/session.jsonl": SESSION_BYTES, f"{BUILD}/task.json": TASK_BYTES},
            1,
            "ignored: 10 file(s) against git's ignore rules",
            [
                f"ignored: {BUILD}/session.jsonl: ignored by the rule build/",
                f"ignored: {BUILD}/task.json: ignored by the rule build/",
                "2 problem(s) under {root}",
            ],
        ),
        (
            "public",
            {"calibration/foo.code-workspace": b"{}\n"},
            1,
            "ignored: 9 file(s) against git's ignore rules",
            [
                "layout: calibration/: belongs to data/private/ alone",
                "1 problem(s) under {root}",
            ],
        ),
        ("-foo", {}, 0, "ignored: 8 file(s) against git's ignore rules", []),
    ],
    ids=[
        "a trajectory folder the build/ rule takes",
        "a calibration file a negated rule includes",
        "a root whose name starts with a dash",
    ],
)
def test_inside_the_work_tree_only_a_real_exclusion_is_named_with_its_rule(
    name: str,
    mutation: Mutation,
    code: int,
    ignored_line: str,
    err: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tracked tier would lose a file under build/ without a word. A file the managed !*.code-workspace rule includes is no exclusion, so its only line is the layout's, and a root named -foo is a path to git, not a switch.

    The scratch folder sits in the work tree, where git's rules reach, and goes with the block.
    """

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="root-check-scratch-") as scratch:
        root = Path(scratch) / name
        shutil.copytree(PUBLIC, root)
        apply(root, mutation)

        outcome = run([str(root)], capsys)

    assert (outcome[0], outcome[1][1], outcome[2]) == (
        code,
        ignored_line,
        [line.format(root=root) for line in err],
    )


def test_a_root_ignored_as_a_whole_skips_the_ignore_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An ignored tier, as data/personal is, loses nothing to a rule, so the check stands down and says so instead of naming every file."""

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="root-check-scratch-") as scratch:
        root = Path(scratch) / "build" / "public"
        shutil.copytree(PUBLIC, root)

        code, out, err = run([str(root)], capsys)

    assert (code, err) == (0, [])
    assert out[1] == f"ignored: skipped, {root} is ignored as a whole"


@pytest.mark.parametrize(
    ("variable", "value", "line"),
    [
        ("GIT_CONFIG_GLOBAL", "{config}", "fatal: bad config line 1 in file {config}"),
        ("GIT_DIR", "no-such-folder", "fatal: not a git repository: 'no-such-folder'"),
    ],
    ids=["a broken global config", "a GIT_DIR naming no repository"],
)
def test_a_git_that_cannot_answer_is_a_problem_never_a_skip(
    variable: str,
    value: str,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a broken config git fails before it can say whether the folder is a repository, and an explicit GIT_DIR that names none fails with its own wording. Read as "outside a work tree" once each, both hid the build/ violation."""

    config = tmp_path / "config"
    config.write_text("[core\n", encoding="utf-8")
    monkeypatch.setenv(variable, value.format(config=config))

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="root-check-scratch-") as scratch:
        root = Path(scratch) / "public"
        shutil.copytree(PUBLIC, root)

        code, out, err = run([str(root)], capsys)

    assert (code, out[1], err) == (
        1,
        "ignored: not measured, git could not answer",
        [
            f"ignored: git could not answer: {line.format(config=config)}",
            f"1 problem(s) under {root}",
        ],
    )


def test_a_wrong_release_is_a_usage_error_before_any_release_file_is_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release file is chosen from the listing before any file is parsed, so --release nope exits 2 with the files unreadable. The same files without the flag show the refusal bites: exit 1 on the first contract file."""

    root = scratch_tiers(tmp_path) / "public"

    def refusing_parse(*args: object) -> object:
        raise PermissionError(13, "Permission denied", str(args[0]))

    monkeypatch.setattr(check_module, "parsed", refusing_parse)

    assert run([str(root), "--release", "nope"], capsys) == (
        2,
        [],
        [f"root check: --release nope: no file releases/nope.yaml under {root}"],
    )
    assert run([str(root)], capsys) == (
        1,
        [],
        [
            f"root check: [Errno 13] Permission denied: '{root / 'profiles' / 'reader' / 'plain.yaml'}'"
        ],
    )


@pytest.mark.parametrize("failing", ["rev-parse", "-q", "--stdin"])
def test_each_git_call_that_fails_is_the_same_problem(
    failing: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whichever of the three git calls exits 128, the question was not answered: a problem with git's line, never a pass by fall-through."""

    git = check_module.git

    def failing_git(
        folder: Path, *args: str, stdin: str = ""
    ) -> subprocess.CompletedProcess[str]:
        if failing in args:
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", "fatal: stand-in failure\nmore\n"
            )

        return git(folder, *args, stdin=stdin)

    monkeypatch.setattr(check_module, "git", failing_git)

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="root-check-scratch-") as scratch:
        root = Path(scratch) / "public"
        shutil.copytree(PUBLIC, root)

        code, out, err = run([str(root)], capsys)

    assert (code, out[1], err) == (
        1,
        "ignored: not measured, git could not answer",
        [
            "ignored: git could not answer: fatal: stand-in failure",
            f"1 problem(s) under {root}",
        ],
    )


def test_the_contract_refuses_a_key_that_is_no_string() -> None:
    """A YAML !!binary key and the same text as a plain key are two keys to the loader and, under a lax str, one key keeping the last value. The loader refuses such a key, and the contract refuses it on its own."""

    release = yaml.load(RELEASE_BYTES, Loader=StrictLoader)
    assert isinstance(release, dict)
    release["trajectories"] = {b"t-0001": "0" * 64, **release["trajectories"]}

    with pytest.raises(ValidationError) as refusal:
        Release.model_validate(release)

    assert [(error["loc"], error["msg"]) for error in refusal.value.errors()] == [
        (("trajectories", "b't-0001'", "[key]"), "Input should be a valid string")
    ]


def test_a_root_that_is_no_folder_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing tier is refused at the command line with exit 2, before any check reads as empty and passes."""

    code, _, err = run([str(tmp_path / "nothing")], capsys)

    assert code == 2
    assert err[-1].endswith(f"argument root: {tmp_path / 'nothing'} is not a folder")


def test_file_hash_is_what_sha256sum_prints(tmp_path: Path) -> None:
    """The owner checks a recorded hash against sha256sum, so the file hash is the plain digest of the bytes, hex, nothing mixed in."""

    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")

    assert (
        file_hash(path)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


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

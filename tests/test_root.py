"""thirdviewbench root check over the hand-written tiers under tests/data/root, and the hashes it compares."""

import hashlib
import json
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
from thirdviewbench.contracts.root import Release, SessionMeta
from thirdviewbench.root.check import StrictLoader
from thirdviewbench.root.hashes import file_hash, folder_hash, session_id
from thirdviewbench.workers import ROOT

# The committed tiers, and the public pointer and release the cases change, relative to the tier.
DATA = ROOT / "tests" / "data" / "root"
PUBLIC = DATA / "public"
SOURCE = Path("sources/example-source")
POINTER = SOURCE / "trajectories" / "t-0001.yaml"
RELEASE = Path("releases/dev-0001.yaml")

# The committed files' bytes, which a case rewrites in one place.
POINTER_BYTES = (PUBLIC / POINTER).read_bytes()
RELEASE_BYTES = (PUBLIC / RELEASE).read_bytes()
SOURCE_YAML = (PUBLIC / SOURCE / "source.yaml").read_bytes()

# The pointer's three references: its own session, the subagent session it stacks, and the similar one personal holds too.
POINTER_DOC = yaml.safe_load(POINTER_BYTES)
TASK = POINTER_DOC["session"]
STACKED = POINTER_DOC["haystack"][0]["ref"]
POOL = POINTER_DOC["haystack"][1]["ref"]
POOL_ID = POOL.split("/")[1]
SESSIONS_FOLDER = SOURCE / "sessions"

# personal's copy of the similar session, under the same name: the one overlap the committed tiers hold.
SHARED = SESSIONS_FOLDER / f"{POOL_ID}.jsonl"

# The shared session's bytes, and the release line pinning the pointer, which with_pointer keeps true.
POOL_BYTES = (PUBLIC / SHARED).read_bytes()
POINTER_LINE = b"  t-0001: " + file_hash(PUBLIC / POINTER).encode() + b"\n"

# Each source's sessions.jsonl, one line per session: the task's line and the shared session's, and the chat source's.
TASK_ID = TASK.split("/")[1]
INDEX = SOURCE / "sessions.jsonl"
INDEX_BYTES = (PUBLIC / INDEX).read_bytes()
INDEX_LINES = INDEX_BYTES.splitlines()
TASK_LINE = next(line for line in INDEX_LINES if TASK_ID.encode() in line)
TASK_LINE_NUMBER = INDEX_LINES.index(TASK_LINE) + 1
POOL_LINE = next(line for line in INDEX_LINES if POOL_ID.encode() in line)
CHAT_INDEX = Path("sources/chat-source/sessions.jsonl")
CHAT_INDEX_BYTES = (PUBLIC / CHAT_INDEX).read_bytes()
CHAT_REF = f"chat-source/{json.loads(CHAT_INDEX_BYTES)['session']}"
CHAT_SOURCE_YAML = (PUBLIC / "sources" / "chat-source" / "source.yaml").read_bytes()

# Query one's two human facts, as written, for the cases that replace the block.
FACTS_ONE = (
    b"      facts:\n"
    b"        - text: One file per line.\n"
    b"          author:\n"
    b"            kind: human\n"
    b"        - text: No prose around the list.\n"
    b"          author:\n"
    b"            kind: human\n"
)

# Two logs a case stores beside the committed ones, under their own content names.
BRACES_ID = hashlib.sha256(b"{}\n").hexdigest()[:12]
BRACKETS_ID = hashlib.sha256(b"[]\n").hexdigest()[:12]
PARENS_ID = hashlib.sha256(b"()\n").hexdigest()[:12]

# The release's rewordings block, as written, for the cases that replace it.
REWORDINGS = (
    b"rewordings:\n"
    b"  plain:\n"
    b"    - Answer with file names only, one per line.\n"
    b"    - File names alone, each on its own line.\n"
)

# What a clean run of the public tier says, outside a git work tree, with {root} the path as given.
CLEAN = [
    "layout: sources 2, sessions 4, trajectories 1, profiles 1, releases 1, calibration absent",
    "sessions: 4 session(s) under 2 source(s)",
    "trajectories: 1 pointer(s) with 3 reference(s)",
    "ignored: skipped, {root} is outside a git work tree",
    "overlap: 4 session(s) against personal",
    "release: dev-0001 over trajectories 1, rewordings 2 for 1 profile(s), profile matched, calibration not present here",
]

# The same run with a second release file, dev-0002, named by --release.
TWO_RELEASES = [
    CLEAN[0].replace("releases 1", "releases 2"),
    *CLEAN[1:5],
    CLEAN[5]
    .replace("dev-0001", "dev-0002")
    .replace("rewordings 2 for 1 profile(s)", "rewordings 0 for 0 profile(s)"),
]

# What a clean run of the test-time private tier says: the personal tier moved under the name the owner keeps the calibration in, which any tier but public may carry.
PRIVATE_CLEAN = [
    "layout: sources 1, sessions 1, trajectories 1, profiles 0, releases 1, calibration present",
    "sessions: 1 session(s) under 1 source(s)",
    "trajectories: 1 pointer(s) with 1 reference(s)",
    "ignored: skipped, {root} is outside a git work tree",
    "overlap: 1 session(s) against public",
    "release: dev-0001 over trajectories 1, rewordings 2 for 1 profile(s), profile not present here, calibration matched",
]

# What a clean run of the committed personal tier says, calibration and all, with no release file to check.
PERSONAL_CLEAN = [
    "layout: sources 1, sessions 1, trajectories 1, profiles 0, releases 0, calibration present",
    "sessions: 1 session(s) under 1 source(s)",
    "trajectories: 1 pointer(s) with 1 reference(s)",
    "ignored: skipped, {root} is outside a git work tree",
    "overlap: 1 session(s) against public",
    "release: skipped, no release file under releases/",
]

# An anchored mapping giving trajectories twice, for a release that merges it in with <<.
MERGE_PREFIX = (
    b"base: &base\n  trajectories:\n    t-0009: "
    + b"0" * 64
    + b"\n  trajectories: {}\n"
)

# A case's changes under a tier: bytes to write at a path, or None to remove the file there.
type Mutation = dict[str, bytes | None]


def short_hash(content: bytes) -> str:
    """The session id these bytes would be stored under."""

    return hashlib.sha256(content).hexdigest()[:12]


def index_line(session: str, agent_model: str | None) -> bytes:
    """One sessions.jsonl line for a log a case stores, with or without an agent model."""

    fields: dict[str, object] = {
        "session": session,
        "upstream_id": f"upstream-{session}",
    }
    if agent_model is not None:
        fields["agent_model"] = agent_model

    fields.update({"tokens": 1, "turns": 2, "user_turns": 1})

    return json.dumps(fields).encode() + b"\n"


def with_pointer(content: bytes) -> Mutation:
    """The pointer rewritten, and the release's hash of it kept true, so a case shows its own line alone."""

    recorded = b"  t-0001: " + hashlib.sha256(content).hexdigest().encode() + b"\n"

    return {
        str(POINTER): content,
        str(RELEASE): RELEASE_BYTES.replace(POINTER_LINE, recorded),
    }


def stacked(reference: str) -> bytes:
    """The pointer's haystack line naming the reference."""

    return f"  - ref: {reference}\n".encode()


def scratch_tiers(tmp_path: Path) -> Path:
    """A scratch copy of the hand-written tiers under one data/ folder, personal's copy of the similar session reworded and renamed, its index line following, so public starts clean."""

    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    personal = data / "personal"
    reworded = POOL_BYTES.replace(b"feat/example", b"feat/other")
    renamed = (personal / SHARED).with_stem(short_hash(reworded))
    (personal / SHARED).rename(renamed)
    renamed.write_bytes(reworded)
    index = personal / INDEX
    index.write_bytes(
        index.read_bytes().replace(POOL_ID.encode(), short_hash(reworded).encode())
    )
    pointer = personal / SOURCE / "trajectories" / "t-0002.yaml"
    pointer.write_bytes(
        pointer.read_bytes().replace(
            POOL.encode(), f"example-source/{short_hash(reworded)}".encode()
        )
    )

    return data


def private_tier(tiers: Path) -> Path:
    """The personal tier moved to private, since a tests/data/root/private could never be committed, with a release file over its trajectory and the calibration the public release records."""

    private = tiers / "private"
    (tiers / "personal").rename(private)
    assert POINTER_LINE in RELEASE_BYTES
    pointer = private / SOURCE / "trajectories" / "t-0002.yaml"
    own_line = b"  t-0002: " + file_hash(pointer).encode() + b"\n"
    (private / "releases").mkdir()
    (private / "releases" / "dev-0001.yaml").write_bytes(
        RELEASE_BYTES.replace(POINTER_LINE, own_line)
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
    """The committed public tier, beside a personal tier sharing nothing with it, is the clean case: exit 0, six lines on stdout, nothing on stderr."""

    root = scratch_tiers(tmp_path) / "public"

    assert run([str(root)], capsys) == (0, clean_lines(root), [])


def test_an_index_written_back_from_its_records_still_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chat line dumped by SessionMeta must omit agent_model, or a round trip would write agent_model: null and the check would refuse the line it had just accepted."""

    root = scratch_tiers(tmp_path) / "public"
    for index in (INDEX, CHAT_INDEX):
        records = [
            SessionMeta.model_validate_json(line)
            for line in (root / index).read_bytes().split(b"\n")
            if line
        ]
        (root / index).write_bytes(
            b"".join(record.model_dump_json().encode() + b"\n" for record in records)
        )

    assert run([str(root)], capsys) == (0, clean_lines(root), [])


def test_a_session_id_a_sibling_tier_holds_is_named_with_every_path_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As committed, personal stores the similar session public's pointer stacks, under the same content name, the leak the check exists for.

    A second file in personal under another source, the same name over other bytes, joins the same line, in
    order: a checker by bytes would name one path, this one by name names both. It counts without its line,
    since the sibling's own check owns its orphans.
    """

    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    root = data / "public"
    other = Path("sources/other-source/sessions") / f"{POOL_ID}.jsonl"
    apply(
        data / "personal",
        {str(other): POOL_BYTES.replace(b"feat/example", b"feat/third")},
    )

    assert run([str(root)], capsys) == (
        1,
        clean_lines(root),
        [
            f"overlap: {SHARED}: also in personal at {SHARED}, {other}",
            f"1 problem(s) under {root}",
        ],
    )


@pytest.mark.parametrize(
    ("mutation", "lines"),
    [
        ({"notes.txt": b"hi\n"}, ["layout: notes.txt: not in the layout"]),
        (
            {f"{SOURCE}/trajectories/t-0003/session.jsonl": b"{}\n"},
            [f"layout: {SOURCE}/trajectories/t-0003/session.jsonl: not in the layout"],
        ),
        (
            {"haystack/pool.jsonl": b"{}\n"},
            ["layout: haystack/pool.jsonl: not in the layout"],
        ),
        (
            {"sources/Bad Source/source.yaml": SOURCE_YAML},
            ["layout: sources/Bad Source: a source name matches [a-z0-9][a-z0-9._-]*"],
        ),
        (
            {f"{SOURCE}/source.yaml": SOURCE_YAML.replace(b"family: cli\n", b"")},
            [f"layout: {SOURCE}/source.yaml: agentic.family: Field required"],
        ),
        (
            {
                f"{SOURCE}/source.yaml": SOURCE_YAML.replace(
                    b"family: cli", b"family: games"
                )
            },
            [
                f"layout: {SOURCE}/source.yaml: agentic.family: Input should be 'swe', 'cli', 'research', 'tools' or 'data'"
            ],
        ),
        (
            {
                f"{SOURCE}/source.yaml": SOURCE_YAML.replace(
                    b"setting: agentic", b"setting: desk"
                )
            },
            [
                f"layout: {SOURCE}/source.yaml: Input tag 'desk' found using 'setting' does not match any of the expected tags: 'chat', 'agentic'"
            ],
        ),
        (
            {
                "sources/chat-source/source.yaml": CHAT_SOURCE_YAML.replace(
                    b"family: chat", b"family: cli"
                )
            },
            [
                "layout: sources/chat-source/source.yaml: chat.family: Input should be 'chat'"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    FACTS_ONE,
                    FACTS_ONE.replace(
                        b"        - text: One file per line.\n", b'        - text: ""\n'
                    ),
                )
            ),
            [
                f"layout: {POINTER}: queries.0.rubric.facts.0.text: String should have at least 1 character"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    stacked(STACKED), stacked("chat-source/aaaaaaaaaaaa")
                )
            ),
            [
                f"trajectories: {POINTER}: haystack chat-source/aaaaaaaaaaaa names a session its source lacks"
            ],
        ),
        (
            {"sources/other-source/trajectories/t-0003.yaml": POINTER_BYTES},
            [
                f"layout: sources/other-source/trajectories/t-0003.yaml: its session {TASK} is not under sources/other-source"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(stacked(STACKED), stacked(CHAT_REF))),
            [
                f"trajectories: {POINTER}: haystack {CHAT_REF} differs in setting: chat, the task's is agentic"
            ],
        ),
        (
            {
                "sources/swe-source/source.yaml": SOURCE_YAML.replace(
                    b"family: cli", b"family: swe"
                ),
                f"sources/swe-source/sessions/{BRACES_ID}.jsonl": b"{}\n",
                "sources/swe-source/sessions.jsonl": index_line(
                    BRACES_ID, "example-model"
                ),
                **with_pointer(
                    POINTER_BYTES.replace(
                        stacked(STACKED), stacked(f"swe-source/{BRACES_ID}")
                    )
                ),
            },
            [
                f"trajectories: {POINTER}: haystack swe-source/{BRACES_ID} differs in family: swe, the task's is cli"
            ],
        ),
        (
            {
                f"{SESSIONS_FOLDER}/{BRACKETS_ID}.jsonl": b"[]\n",
                str(INDEX): INDEX_BYTES + index_line(BRACKETS_ID, "other-model"),
                **with_pointer(
                    POINTER_BYTES.replace(
                        stacked(STACKED), stacked(f"example-source/{BRACKETS_ID}")
                    )
                ),
            },
            [
                f"trajectories: {POINTER}: haystack example-source/{BRACKETS_ID} differs in agent_model: other-model, the task's is example-model"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"    author:\n      kind: dataset\n", b"    author: dataset\n"
                )
            ),
            [
                f"layout: {POINTER}: queries.0.author: Input should be a valid dictionary or object to extract fields from"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(b"      reasoning: medium\n", b"", 1)),
            [f"layout: {POINTER}: queries.1.author.model.reasoning: Field required"],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"    author:\n      kind: dataset\n",
                    b"    author:\n      kind: dataset\n    score: 0.5\n",
                )
            ),
            [
                f"layout: {POINTER}: queries.0: Value error, a query from the dataset or a human has no score"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"    author:\n      kind: dataset\n",
                    b"    author:\n      kind: dataset\n    score: null\n",
                )
            ),
            [
                f"layout: {POINTER}: queries.0: Value error, a query from the dataset or a human has no score"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(b"    score: 0.91\n", b"")),
            [
                f"layout: {POINTER}: queries.1: Value error, a query a model drafted carries its score"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"          author:\n            kind: human\n",
                    b"          author:\n            kind: human\n          score: 0.5\n",
                    1,
                )
            ),
            [
                f"layout: {POINTER}: queries.0.rubric.facts.0: Value error, a fact from the dataset or a human has no score"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(b"          score: 0.88\n", b"")),
            [
                f"layout: {POINTER}: queries.1.rubric.facts.0: Value error, a fact a model drafted carries its score"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.split(b"drafting:\n")[0]),
            [
                f"layout: {POINTER}: Value error, a trajectory with a model-drafted query or fact carries its drafting record"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.split(b"drafting:\n")[0] + b"drafting: null\n"),
            [
                f"layout: {POINTER}: Value error, a trajectory with a model-drafted query or fact carries its drafting record"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.split(b"  drafters:\n")[0]
                + b"  drafters: []\n"
                + POINTER_BYTES.split(b"  scorer: ")[1].join([b"  scorer: ", b""])
            ),
            [
                f"layout: {POINTER}: drafting.drafters: List should have at least 1 item after validation, not 0"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"            id: other-model\n",
                    b"            id: fourth-model\n",
                    1,
                )
            ),
            [
                f"layout: {POINTER}: Value error, queries[1].rubric.facts[1] names the drafter fourth-model, which the drafting record lacks"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(b"    score: 0.91\n", b"    score: 0.5\n")
            ),
            [
                f"layout: {POINTER}: Value error, queries[1] scores 0.5 under the drafting threshold 0.75"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"          score: 0.8\n", b"          score: 0.5\n"
                )
            ),
            [
                f"layout: {POINTER}: Value error, queries[1].rubric.facts[2] scores 0.5 under the drafting threshold 0.75"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(b"    score: 0.91\n", b"    score: 1.5\n")
            ),
            [
                f"layout: {POINTER}: queries.1.score: Input should be less than or equal to 1"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(b"    score: 0.91\n", b"    score: true\n")
            ),
            [f"layout: {POINTER}: queries.1.score: Input should be a valid number"],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"    similarity: 0.9\n", b"    similarity: 1.5\n"
                )
            ),
            [
                f"layout: {POINTER}: drafting.thresholds.similarity: Input should be less than or equal to 1"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.split(b"queries:\n")[0] + b"queries: []\n"),
            [
                f"layout: {POINTER}: queries: List should have at least 1 item after validation, not 0"
            ],
        ),
        (
            {str(INDEX): INDEX_BYTES.replace(TASK_LINE + b"\n", b"")},
            [
                f"layout: {SESSIONS_FOLDER}/{TASK_ID}.jsonl: no line for it in sessions.jsonl"
            ],
        ),
        (
            {f"{SESSIONS_FOLDER}/{TASK_ID}.jsonl": None},
            [
                f"layout: {INDEX}:{TASK_LINE_NUMBER}: session {TASK_ID} has no log sessions/{TASK_ID}.jsonl",
                f"trajectories: {POINTER}: session {TASK} names a session its source lacks",
            ],
        ),
        (
            {str(INDEX): INDEX_BYTES + TASK_LINE + b"\n"},
            [f"layout: {INDEX}:{len(INDEX_LINES) + 1}: session {TASK_ID} given twice"],
        ),
        (
            {str(INDEX): INDEX_BYTES + b"nope\n"},
            [
                f"layout: {INDEX}:{len(INDEX_LINES) + 1}: Invalid JSON: expected ident at line 1 column 2"
            ],
        ),
        (
            {str(INDEX): INDEX_BYTES + b"[1]\n"},
            [f"layout: {INDEX}:{len(INDEX_LINES) + 1}: Input should be an object"],
        ),
        (
            {f"{SESSIONS_FOLDER}/{PARENS_ID.upper()}.jsonl": b"()\n"},
            [
                f"layout: {SESSIONS_FOLDER}/{PARENS_ID.upper()}.jsonl: no line for it in sessions.jsonl",
                f"sessions: {SESSIONS_FOLDER}/{PARENS_ID.upper()}.jsonl: named {PARENS_ID.upper()}, its content hashes to {PARENS_ID}",
            ],
        ),
        (
            {f"{SESSIONS_FOLDER}/{POOL_ID}0.jsonl": POOL_BYTES},
            [
                f"layout: {SESSIONS_FOLDER}/{POOL_ID}0.jsonl: no line for it in sessions.jsonl",
                f"sessions: {SESSIONS_FOLDER}/{POOL_ID}0.jsonl: named {POOL_ID}0, its content hashes to {POOL_ID}",
            ],
        ),
        (
            {f"{SOURCE}/trajectories/bad id.yaml": POINTER_BYTES},
            [
                f"layout: {SOURCE}/trajectories/bad id.yaml: a trajectory id matches [a-z0-9][a-z0-9._-]*"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    FACTS_ONE,
                    b"      facts: []\n",
                )
            ),
            [
                f"layout: {POINTER}: queries.0.rubric.facts: List should have at least 1 item after validation, not 0"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(b"prompt: Now the docs folder.", b'prompt: ""')
            ),
            [
                f"layout: {POINTER}: queries.0.prompt: String should have at least 1 character"
            ],
        ),
        (
            {
                f"{SOURCE}/source.yaml": SOURCE_YAML.replace(
                    b"license: CC-BY-4.0", b'license: ""'
                )
            },
            [
                f"layout: {SOURCE}/source.yaml: agentic.license: String should have at least 1 character"
            ],
        ),
        (
            {f"{SESSIONS_FOLDER}/aaaaaaaaaaaa.yaml": b"x: 1\n"},
            [f"layout: {SESSIONS_FOLDER}/aaaaaaaaaaaa.yaml: not in the layout"],
        ),
        (
            {str(INDEX): INDEX_BYTES.replace(b'"user_turns": 2', b'"user_turns": 9')},
            [
                f"layout: {INDEX}:{TASK_LINE_NUMBER}: Value error, user_turns 9 exceeds turns 4"
            ],
        ),
        (
            {str(INDEX): INDEX_BYTES.replace(b'"tokens": 48', b'"tokens": -1')},
            [
                f"layout: {INDEX}:{TASK_LINE_NUMBER}: tokens: Input should be greater than or equal to 0"
            ],
        ),
        (
            {str(INDEX): INDEX_BYTES.replace(b'"tokens": 48', b'"tokens": true')},
            [
                f"layout: {INDEX}:{TASK_LINE_NUMBER}: tokens: Input should be a valid integer"
            ],
        ),
        (
            {
                str(INDEX): INDEX_BYTES.replace(
                    b'"upstream_id": "session-0001"', b'"upstream_id": ""'
                )
            },
            [
                f"layout: {INDEX}:{TASK_LINE_NUMBER}: upstream_id: String should have at least 1 character"
            ],
        ),
        (
            {
                str(INDEX): INDEX_BYTES.replace(
                    b'"agent_model": "example-model"', b'"agent_model": null', 1
                )
            },
            [
                f"sessions: {INDEX}:{TASK_LINE_NUMBER}: agent_model missing, the source is agentic"
            ],
        ),
        (
            {
                str(INDEX): INDEX_BYTES.replace(
                    b'"agent_model": "example-model", ', b"", 1
                )
            },
            [
                f"sessions: {INDEX}:{TASK_LINE_NUMBER}: agent_model missing, the source is agentic"
            ],
        ),
        (
            {
                str(CHAT_INDEX): CHAT_INDEX_BYTES.replace(
                    b'"upstream_id": "chat-0001", ',
                    b'"upstream_id": "chat-0001", "agent_model": "example-model", ',
                )
            },
            [f"sessions: {CHAT_INDEX}:1: agent_model present, the source is chat"],
        ),
        (
            {
                str(CHAT_INDEX): CHAT_INDEX_BYTES.replace(
                    b'"upstream_id": "chat-0001", ',
                    b'"upstream_id": "chat-0001", "agent_model": null, ',
                )
            },
            [f"sessions: {CHAT_INDEX}:1: agent_model present, the source is chat"],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    FACTS_ONE,
                    b"      facts: !!set {a: null, b: null}\n",
                )
            ),
            [
                f"layout: {POINTER}: queries.0.rubric.facts: Input should be a valid list"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(TASK.encode(), b"nope")),
            [
                f"layout: {POINTER}: session: String should match pattern '^[a-z0-9][a-z0-9._-]*/[0-9a-f]{{12}}$'"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(b"kind: subagent", b"kind: Sub Agent")),
            [
                f"layout: {POINTER}: haystack.0.kind: String should match pattern '^[a-z0-9]+(-[a-z0-9]+)*$'"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    b"    kind: subagent\n", b"    kind: subagent\n    note: x\n"
                )
            ),
            [f"layout: {POINTER}: haystack.0.note: Extra inputs are not permitted"],
        ),
        (
            {
                f"{SESSIONS_FOLDER}/000000000000.jsonl": b"{}\n",
                str(INDEX): INDEX_BYTES + index_line("000000000000", "example-model"),
            },
            [
                f"sessions: {SESSIONS_FOLDER}/000000000000.jsonl: named 000000000000, its content hashes to {short_hash(b'{}' + b'\n')}"
            ],
        ),
        (
            {
                f"sources/other-source/sessions/{POOL_ID}.jsonl": POOL_BYTES,
                "sources/other-source/sessions.jsonl": POOL_LINE + b"\n",
            },
            [
                f"sessions: sources/other-source/sessions/{POOL_ID}.jsonl: id {POOL_ID} also under {SOURCE}"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(stacked(STACKED), stacked("other/aaaaaaaaaaaa"))
            ),
            [
                f"trajectories: {POINTER}: haystack other/aaaaaaaaaaaa names a source this tier lacks"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    stacked(STACKED), stacked("example-source/aaaaaaaaaaaa")
                )
            ),
            [
                f"trajectories: {POINTER}: haystack example-source/aaaaaaaaaaaa names a session its source lacks"
            ],
        ),
        (
            with_pointer(
                POINTER_BYTES.replace(
                    f"session: {TASK}".encode(), b"session: example-source/aaaaaaaaaaaa"
                )
            ),
            [
                f"trajectories: {POINTER}: session example-source/aaaaaaaaaaaa names a session its source lacks"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(stacked(STACKED), stacked(TASK))),
            [
                f"layout: {POINTER}: Value error, haystack {TASK} is the trajectory's own session"
            ],
        ),
        (
            with_pointer(POINTER_BYTES.replace(stacked(POOL), stacked(STACKED))),
            [f"layout: {POINTER}: Value error, haystack {STACKED} is listed twice"],
        ),
        (
            {"sources/a-source/trajectories/t-0001.yaml": POINTER_BYTES},
            [
                f"layout: {POINTER}: id t-0001 also under sources/a-source",
                f"layout: sources/a-source/trajectories/t-0001.yaml: its session {TASK} is not under sources/a-source",
            ],
        ),
        (
            {str(POINTER): POINTER_BYTES + b"# a note\n"},
            [
                "release: dev-0001: trajectory t-0001 hash differs from trajectories/t-0001.yaml"
            ],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"t-0001:", b"t-0009:")},
            ["release: dev-0001: trajectory t-0009 is not in this root"],
        ),
        (
            {str(RELEASE): RELEASE_BYTES.replace(b"  t-0001: ", b'  "bad id": ')},
            [
                f"layout: {RELEASE}: trajectories.bad id.[key]: String should match pattern '^[a-z0-9][a-z0-9._-]*$'"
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
                    b"tokenizer: o200k_base", b"tokenizer: 2026-02-30"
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
            {"profiles/reader/plain.yaml": b"- plain\n"},
            [
                "layout: profiles/reader/plain.yaml: Input should be a valid dictionary",
                "release: dev-0001: profile hash matches no file under profiles/",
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
                f"layout: {RELEASE}: YAML: a mapping key must be a plain string at line {RELEASE_BYTES.split(b'\n').index(POINTER_LINE[:-1]) + 1}, column 3"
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
        "a trajectory folder of the old layout",
        "a haystack folder of the old layout",
        "a source named outside the rule",
        "a source.yaml without a family",
        "a source.yaml with an unknown family",
        "a source.yaml with an unknown setting",
        "a chat source of an agentic family",
        "a pointer with an empty fact",
        "a dangling reference into another source, one line",
        "a pointer whose session is another source's",
        "a chat session stacked under an agentic task",
        "a session of another family stacked",
        "a session of another agent model stacked",
        "a pointer whose author is a bare string",
        "a pointer whose model author has no reasoning effort",
        "a dataset query carrying a score",
        "a dataset query carrying a null score",
        "a model query without its score",
        "a human fact carrying a score",
        "a model fact without its score",
        "a drafted pointer without its drafting record",
        "a drafted pointer with a null drafting record",
        "a drafting record with no drafter",
        "a fact by a drafter the record lacks",
        "a query scored under the drafting threshold",
        "a fact scored under the drafting threshold",
        "a query score above one",
        "a query score that is a boolean",
        "a similarity threshold above one",
        "a pointer with no query",
        "a referenced log without its line",
        "a line without its log",
        "a session given twice in the index",
        "an index line that is not JSON",
        "an index line that is no object",
        "a session stem in uppercase",
        "a session stem of thirteen characters",
        "a trajectory id with a space",
        "a pointer whose facts are empty",
        "a pointer whose prompt is empty",
        "a source.yaml with an empty license",
        "a stray yaml under sessions",
        "a line with more user turns than turns",
        "a line with negative tokens",
        "a line whose tokens are a boolean",
        "a line with an empty upstream id",
        "an agentic session with a null agent model",
        "an agentic session without the agent model key",
        "a chat session with an agent model",
        "a chat session with a null agent model key",
        "a pointer whose facts are a set",
        "a pointer whose session is no reference",
        "a pointer whose entry kind is no slug",
        "a pointer entry with an extra field",
        "a session named unlike its content",
        "a session id under two sources",
        "a pointer naming a source the tier lacks",
        "a pointer naming a session its source lacks",
        "a pointer whose own session is no session",
        "a pointer stacking its own session, the contract's refusal",
        "a pointer listing a session twice, the contract's refusal",
        "a trajectory id under two sources",
        "a release whose pointer hash is stale",
        "a release naming a trajectory not here",
        "a release keyed by a trajectory id with a space",
        "a release that is not YAML",
        "a release with an impossible date",
        "a release that is not UTF-8",
        "a release with a NUL",
        "a release giving a key twice",
        "a release whose seed is a boolean",
        "a release with another row kind",
        "a release whose rewordings are a count",
        "a profile that is no mapping",
        "a release whose profile hash matches no file",
        "a release rewording a profile not here",
        "a release merging an anchored mapping",
        "a release with two merge keys",
        "a release tagged a map over a sequence",
        "a release whose seed is an empty tagged int",
        "a release with a bad tagged timestamp",
        "a release whose rewordings are a set",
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
    sessions = root / SOURCE / "sessions"
    (sessions / "link.jsonl").symlink_to(root / SHARED)
    (sessions / "broken.jsonl").symlink_to(sessions / "missing.jsonl")

    expected = clean_lines(root)
    expected[0] = expected[0].replace("releases 1", "releases 0")
    expected[5] = "release: skipped, no release file under releases/"

    assert run([str(root)], capsys) == (
        1,
        expected,
        [
            "layout: releases: a symlink, which a tier never holds",
            f"layout: {SOURCE}/sessions/broken.jsonl: a symlink, which a tier never holds",
            f"layout: {SOURCE}/sessions/link.jsonl: a symlink, which a tier never holds",
            f"3 problem(s) under {root}",
        ],
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_folder_the_walk_cannot_list_ends_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With listing personal's sources refused, the committed overlap read as clean once. An unreadable folder, in a sibling too, ends the run with the error, exit 1."""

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
    """A tier that is not public may carry a calibration folder, and one with no release file says so and passes."""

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
        expected[5] = expected[5].replace(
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
                *CLEAN[1:5],
                "release: skipped, no release file under releases/",
            ],
        ),
        (
            "../personal",
            [*CLEAN[:4], "overlap: skipped, no tier beside {root}", CLEAN[5]],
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
            RELEASE_BYTES.replace(REWORDINGS, b"rewordings: {}\n")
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
            {
                "sources/build/LICENSE.md": b"# License\n",
                "sources/build/source.yaml": SOURCE_YAML,
            },
            1,
            "ignored: 15 file(s) against git's ignore rules",
            [
                "ignored: sources/build/LICENSE.md: ignored by the rule build/",
                "ignored: sources/build/source.yaml: ignored by the rule build/",
                "2 problem(s) under {root}",
            ],
        ),
        (
            "public",
            {"calibration/foo.code-workspace": b"{}\n"},
            1,
            "ignored: 14 file(s) against git's ignore rules",
            [
                "layout: calibration/: not in the public tier",
                "1 problem(s) under {root}",
            ],
        ),
        ("-foo", {}, 0, "ignored: 13 file(s) against git's ignore rules", []),
    ],
    ids=[
        "a source folder the build/ rule takes",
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
    """A tracked tier would lose a source named build without a word. A file the managed !*.code-workspace rule includes is no exclusion, so its only line is the layout's, and a root named -foo is a path to git, not a switch.

    The scratch folder sits in the work tree, where git's rules reach, and goes with the block.
    """

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="root-check-scratch-") as scratch:
        root = Path(scratch) / name
        shutil.copytree(PUBLIC, root)
        apply(root, mutation)

        outcome = run([str(root)], capsys)

    assert (outcome[0], outcome[1][3], outcome[2]) == (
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
    assert out[3] == f"ignored: skipped, {root} is ignored as a whole"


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

    assert (code, out[3], err) == (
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

    assert (code, out[3], err) == (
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


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("data/public/sources/x/sessions/aaaaaaaaaaaa.jsonl", "unset"),
        ("tests/data/root/public/sources/x/sessions/aaaaaaaaaaaa.jsonl", "unset"),
        ("data/public/sources/x/trajectories/t-0001.yaml", "unset"),
        ("tests/data/root/public/sources/x/trajectories/t-0001.yaml", "unset"),
        ("data/public/sources/x/sessions.jsonl", "auto"),
        ("data/public/sources/sessions/sessions.jsonl", "auto"),
        ("data/public/sources/trajectories/source.yaml", "auto"),
    ],
    ids=[
        "a log under data",
        "a log under the test tiers",
        "a pointer under data",
        "a pointer under the test tiers",
        "the sessions index stays text",
        "a source named sessions keeps its index as text",
        "a source named trajectories keeps its source.yaml as text",
    ],
)
def test_a_session_log_is_stored_byte_for_byte(path: str, value: str) -> None:
    """A log is named by the sha256 of its bytes and a release pins a pointer file's, and the fleet's text=auto converts CRLF to LF as a file is added to the index, so after a clone the name stays and neither hash matches.

    The repository's own .gitattributes keeps every log and pointer out of normalization, the index
    beside the logs in.
    """

    answer = subprocess.run(
        ["git", "-C", str(ROOT), "check-attr", "text", "--", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert answer == f"{path}: text: {value}"


def test_a_root_that_is_no_folder_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing tier is refused at the command line with exit 2, before any check reads as empty and passes."""

    code, _, err = run([str(tmp_path / "nothing")], capsys)

    assert code == 2
    assert err[-1].endswith(f"argument root: {tmp_path / 'nothing'} is not a folder")


def test_file_hash_is_what_sha256sum_prints_and_a_session_id_its_first_twelve(
    tmp_path: Path,
) -> None:
    """The owner checks a recorded hash against sha256sum, so the file hash is the plain digest of the bytes, hex, nothing mixed in, and a session's name is its first twelve digits."""

    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")

    assert (
        file_hash(path)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert session_id(path) == "ba7816bf8f01"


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

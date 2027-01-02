"""What the root build test modules share: the hand-written records and their sessions, the two sources, one run and one build in hand, the tier's files, tables and stats, a planted file or table, a failing move, and the report's named problems."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import thirdviewbench.data.build.build.build as build_module
from thirdviewbench.arguments import GivenFolder
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import BuildRecord, BuildReport
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import Truncation
from thirdviewbench.contracts.store import (
    LICENSE_MD,
    SESSIONS_FILE,
    SOURCE_YAML,
    TASKS_FILE,
    TIER_FILE,
    SessionRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.build.build.landing import PART
from thirdviewbench.data.build.build.records import row_of
from thirdviewbench.data.build.build.tier import counter_for
from thirdviewbench.data.build.folder.documents import yaml_bytes
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.build.text.truncation import REFERENCE
from thirdviewbench.data.store import (
    SESSIONS_TABLE,
    TASKS_TABLE,
    read_rows,
    write_rows,
)
from thirdviewbench.data.survey.sources.records import session_bytes
from thirdviewbench.workers import PACKAGE

# The committed inputs: four records over two sources with one trajectory, and one more record with a trajectory of its own.
DATA = PACKAGE / "tests" / "data" / "root-build"


FIRST = DATA / "records.jsonl"


SECOND = DATA / "second.jsonl"


RECORDS: list[dict[str, Any]] = [
    json.loads(line) for line in FIRST.read_bytes().splitlines()
]


SECOND_RECORD: dict[str, Any] = json.loads(SECOND.read_bytes())


AGENT = "example-agent"


CHAT = "example-chat"


# The session ids the records hash to, as the tier will name them.
SESSIONS = [
    session_id_of(session_bytes(BuildRecord.model_validate(record).messages))
    for record in RECORDS
]


SECOND_SESSION = session_id_of(
    session_bytes(BuildRecord.model_validate(SECOND_RECORD).messages)
)


OTHER_BYTES = b"{}\n"


OTHER_SESSION = session_id_of(OTHER_BYTES)


# Text from the records' messages, which no problem and no stderr line may carry.
TEXTS = ["Rename the branch.", "feat/example", "List the files here", "ten words"]


# A system prompt of example conventions, 121 tokens under o200k_base and 106 words, which every hand-written session a test
# feeds the build opens with, so a session of a line or two stands past the build's floor, MIN_SESSION_TOKENS, under either
# tokenizer; it names no format, so no tag reads it, and no turn of the two sides changes.
PROMPT_TEXT = (
    "You are working in an example repository checkout for this session. Read a file before you change it, "
    "keep each change small, and run the checks after every edit so a mistake shows at once. Stay inside the "
    "repository: the home folder, the network and the system packages are out of bounds. When a command fails, "
    "show its error and stop rather than guessing at a fix. Prefer the tools the repository already has over "
    "new ones, and leave its formatting as you found it. At the end, say what you changed, what you ran, and "
    "what is left for the next person to pick up."
)


# The prompt as a record's message, the first message of the committed records and of every session built here.
PROMPT: dict[str, Any] = {
    "role": "system",
    "text": PROMPT_TEXT,
    "tool_calls": [],
    "kind": "system",
    "provenance": "recorded",
}


# tier.yaml's truncation record as the writer dumps the reference configuration.
TRUNCATION_LINES = (
    b"tool_output_truncation:\n  name: head_tail\n  version: 2\n  threshold: 40000\n"
    b"  head: 20000\n  tail: 20000\n"
    b"drafted_truncation:\n  name: head_tail\n  version: 2\n  threshold: 40000\n"
    b"  head: 20000\n  tail: 20000\n"
)


# A tier.yaml that says seed 9, where the records say 7.
OTHER_TIER_FILE = (
    b"seed: 9\ntokenizer: o200k_base\n"
    + TRUNCATION_LINES
    + b"calibration_sha256: null\nembedder: null\nnear_duplicate: null\n"
)


# The second record's messages with other text behind the prompt: the same key, other bytes.
OTHER_MESSAGES = [
    PROMPT,
    {
        "role": "user",
        "text": "Rename the tag.",
        "tool_calls": [],
        "kind": "human",
        "provenance": "recorded",
    },
    {
        "role": "assistant",
        "text": "v2",
        "tool_calls": [],
        "kind": "assistant",
        "provenance": "recorded",
    },
]


# A pick of the second agent record, the survey's identity of its run: two picks differ by the run id alone.
PICK = {
    "source": AGENT,
    "raw_session_sha256": "a" * 64,
    "task_sha256": "0" * 64,
    "repo_sha256": None,
    "session_model": "example-model",
    "source_id": "run-0002",
    "kind": "trajectory",
    "revision": {"kind": "files"},
}

# The run PICK names, which no problem and no stderr line may carry.
RUN = PICK["raw_session_sha256"]


# A distinctive text planted where a record fails its contract, in the five shapes pydantic reports differently.
SENTINEL = "quartz-lantern"


def fresh() -> list[dict[str, Any]]:
    """The first input's records, each a copy a case may change."""

    return [json.loads(line) for line in FIRST.read_bytes().splitlines()]


def input_file(
    tmp_path: Path, lines: Sequence[object], name: str = "records.jsonl"
) -> Path:
    """A records file beside the tiers, under the name given: each line a JSON document, or a text written as it is."""

    path = tmp_path / "input" / name
    path.parent.mkdir(exist_ok=True)
    texts = [line if isinstance(line, str) else json.dumps(line) for line in lines]
    path.write_text("".join(text + "\n" for text in texts), encoding="utf-8")

    return path


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The command over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(["root", *argv])
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()


def build(
    tmp_path: Path, records: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str], BuildReport]:
    """The build into the public tier under tmp_path/data, with its report read back from --report."""

    report = tmp_path / "report.json"
    root = tmp_path / "data" / "public"
    root.parent.mkdir(exist_ok=True)
    code, out, err = run(
        ["build", str(root), "--from", str(records), "--report", str(report)], capsys
    )

    return code, out, err, BuildReport.model_validate_json(report.read_bytes())


def written_files(sources: Sequence[str], with_tasks: Sequence[str] = ()) -> set[str]:
    """The files a build leaves under the root, by the layout: tier.yaml, and under each source its source.yaml, LICENSE.md and sessions table, with the tasks table under each source whose records carried a trajectory."""

    files = {TIER_FILE}
    for source in sources:
        files.update(
            f"sources/{source}/{name}"
            for name in (SOURCE_YAML, LICENSE_MD, SESSIONS_FILE)
        )

    files.update(f"sources/{source}/{TASKS_FILE}" for source in with_tasks)

    return files


def files_of(root: Path) -> dict[str, bytes]:
    """Every file under the root by its relative POSIX path, none for a root that is not there."""

    if not root.is_dir():
        return {}

    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def stats_of(root: Path) -> dict[str, tuple[int, int]]:
    """Every file under the root by its relative POSIX path, as its inode and its modification time, which a rewrite of the same bytes changes."""

    return {
        path.relative_to(root).as_posix(): (path.stat().st_ino, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def plant(data: Path, planted: dict[str, bytes]) -> None:
    """Write each planted file under the data folder, the data folder and theirs made."""

    data.mkdir(parents=True, exist_ok=True)
    for relative, content in planted.items():
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def named(report: BuildReport) -> list[tuple[int, str | None, str | None, str]]:
    """The report's problems as (line, source, source id, name)."""

    return [
        (problem.line, problem.source, problem.source_id, problem.name)
        for problem in report.problems
    ]


def failing_move(monkeypatch: pytest.MonkeyPatch, at: int) -> None:
    """Path.replace raising on the at-th move of a part over its final path, every other move as it is; the store writer's own rename onto a part, whose target is a part, is no move."""

    calls = [0]
    real = Path.replace

    def replace(self: Path, target: Path) -> Path:
        if not str(target).endswith(PART):
            calls[0] += 1
        if calls[0] == at and not str(target).endswith(PART):
            raise OSError(5, "Input/output error")

        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)


def row_for(record: dict[str, Any], truncation: Truncation = REFERENCE) -> SessionRow:
    """The session row the build writes for the record under the truncation, through the build's own derivation: the in-memory row a stored one is held equal to."""

    parsed = BuildRecord.model_validate(record)

    return row_of(parsed, counter_for(parsed.tier.tokenizer), truncation)


def sessions_of(root: Path, source: str) -> list[SessionRow]:
    """The source's sessions table under the root, read back through the store's reader."""

    return read_rows(root / "sources" / source / SESSIONS_FILE, SESSIONS_TABLE)


def trajectories_of(root: Path, source: str) -> list[TaskRow]:
    """The source's tasks table under the root, read back through the store's reader."""

    return read_rows(root / "sources" / source / TASKS_FILE, TASKS_TABLE)


def plant_sessions(root: Path, source: str, rows: Sequence[SessionRow]) -> None:
    """The source's sessions table under the root written as the rows, its folders made: what a case plants or rewrites before a build."""

    path = root / "sources" / source / SESSIONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, SESSIONS_TABLE, rows)


def plant_trajectories(root: Path, source: str, rows: Sequence[TaskRow]) -> None:
    """The source's tasks table under the root written as the rows, its folders made."""

    path = root / "sources" / source / TASKS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, TASKS_TABLE, rows)


def tier_file_bytes(
    tokenizer: str = "o200k_base",
    truncation: Truncation = REFERENCE,
    drafting: dict[str, Any] | None = RECORDS[0]["tier"]["drafting"],
) -> bytes:
    """tier.yaml as the build writes it for the tokenizer and the truncation with the records' seed, and the drafting the records carry unless given otherwise."""

    return yaml_bytes(
        TierFile.model_validate(
            {
                "seed": 7,
                "tokenizer": tokenizer,
                "tool_output_truncation": truncation.model_dump(),
                "drafted_truncation": truncation.model_dump(),
                "calibration_sha256": None,
                "embedder": None,
                "near_duplicate": None,
                "drafting": drafting,
            }
        )
    )


def plant_tier_file(root: Path, tokenizer: str = "o200k_base") -> None:
    """tier.yaml under the root for the tokenizer under the reference truncation, the root made."""

    root.mkdir(parents=True, exist_ok=True)
    (root / TIER_FILE).write_bytes(tier_file_bytes(tokenizer, drafting=None))


def write(records: Path | list[BuildRecord], out_dir: Path) -> BuildReport:
    """The build's write under the reference truncation, which every input here is well under."""

    return build_module.write(
        records, GivenFolder(Given(str(out_dir)), out_dir), REFERENCE
    )


def assert_no_text(report: BuildReport, err: list[str]) -> None:
    """No problem and no stderr line carries a byte of the records' messages."""

    for text in TEXTS:
        assert text not in report.model_dump_json()
        assert all(text not in line for line in err)

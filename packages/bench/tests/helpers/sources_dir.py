"""A hand-written --sources-dir: one registry over one coding adapter reading a JSON Lines file, committed as a clean clone of its own, with its bytecode caches ignored, so a survey pins it as the command pins one."""

import json
import subprocess
from pathlib import Path

# The hand-written adapter of the directory's one source, in the public package's own shape: the format readers and the records imported from the package, the rows read from the JSON Lines file the test writes.
ADAPTER = '''"""The example set of a sources directory: one JSON Lines file of coding runs."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from thirdviewbench.contracts.root import Pillar
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    Source,
    agentic_source,
)

NAME = "{name}"

PILLAR: Pillar = "coding"


def groups_of(boundary: Boundary, location: str, columns: Sequence[str]) -> list[RowGroup]:
    del boundary, columns
    path = Path(location)

    return [RowGroup(location, 0, len(path.read_text().splitlines()), path.stat().st_size)]


def rows_of(boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None) -> Iterator[Row]:
    del boundary
    for line in Path(group.location).read_text().splitlines()[:limit]:
        row = json.loads(line)
        yield {{column: row[column] for column in columns}}


def run_of(row: Row) -> Run:
    return Run(
        source=NAME,
        source_id=row["id"],
        pillar=PILLAR,
        session_model="example-model",
        repository=None,
        task=row["id"],
        task_kind="example",
        language="en",
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(role="user", kind="human", provenance="recorded", text="List the files here.", tool_calls=[]),
            Message(role="assistant", kind="assistant", provenance="recorded", text="", tool_calls=[ToolCall(name="ls", arguments={{"path": "."}})]),
            Message(role="tool", kind="tool_result", provenance="recorded", text="a.txt", tool_calls=[]),
            Message(role="assistant", kind="assistant", provenance="recorded", text="Final report: a.txt.", tool_calls=[]),
        ],
    )


SOURCE = Source(
    name=NAME,
    record=agentic_source(PILLAR, "swe", "https://example.com/dir-set", "MIT", "public"),
    entries=(FileEntry(path="{rows}"),),
    columns=("id",),
    reader=Reader(groups=groups_of, rows=rows_of),
    version="1",
    run_of=run_of,
    grading="none",
)
'''

# The directory's registry file, in the public registry's shape: NAME, the blocks by pillar, SOURCES through records.registered, its adapter imported relative to the file.
REGISTRY = '''"""The example sources directory's registry."""

from thirdviewbench.data.survey.sources.records import registered

from .coding import {module}

NAME = "{name}"

BLOCKS = {{
    # coding
    "coding": ({module}.SOURCE,),
}}

SOURCES = registered(BLOCKS)
'''


def committed(clone: Path, message: str) -> None:
    """Every change under the clone committed under an example identity, so no test reads the machine's git config."""

    subprocess.run(["git", "add", "-A"], cwd=clone, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=a@example.com",
            "-c",
            "user.name=a",
            "commit",
            "-q",
            "-m",
            message,
        ],
        cwd=clone,
        check=True,
    )


def written_dir(
    root: Path,
    registry_name: str = "example-private",
    source_name: str = "example-dir-set",
    module: str = "example_dir_set",
) -> Path:
    """A sources directory under the root, a clean clone of its own: registry.py, coding/<module>.py and the rows file its source reads, committed, the bytecode caches a worker's import writes ignored."""

    folder = root / registry_name
    (folder / "coding").mkdir(parents=True)
    rows = folder / "rows.jsonl"
    rows.write_text(
        "".join(json.dumps({"id": f"r{index}"}) + "\n" for index in range(3)),
        encoding="utf-8",
    )
    (folder / "coding" / f"{module}.py").write_text(
        ADAPTER.format(name=source_name, rows=rows), encoding="utf-8"
    )
    (folder / "registry.py").write_text(
        REGISTRY.format(module=module, name=registry_name), encoding="utf-8"
    )
    (folder / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    committed(folder, "root")

    return folder

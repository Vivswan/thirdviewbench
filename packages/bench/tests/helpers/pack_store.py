"""What the pack data and pack upload tests share: a scratch store under tmp_path, the plan's lines over it, the needle file of example values, two planters of a text into the store's tables, and one run of a command.

The store's three tiers come from the committed text tier under tests/data/pack/tier, their
tables written from the root helpers' rows through the store's writer.
"""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.root import (
    CONTINUATION,
    SUBAGENT,
    TASK,
    message,
    session_row,
    write_table,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import TIER_NAMES
from thirdviewbench.contracts.store import CONTINUATIONS_FILE, SESSIONS_FILE
from thirdviewbench.data.store import CONTINUATIONS_TABLE, SESSIONS_TABLE
from thirdviewbench.readers.needles import needle_id
from thirdviewbench.workers import PACKAGE

# The committed text tier: tier.yaml, one source with its source file and no LICENSE.md, and a calibration folder of one file.
TIER = PACKAGE / "tests" / "data" / "pack" / "tier"

# The example run's work folder the pack run tests plant, a public-tier run, unscored: three archive files.
RUN = PACKAGE / "tests" / "data" / "pack" / "run"

# The one source of the scratch tiers, the folder the committed source file sits under, and the public tier, the one with no calibration folder.
SOURCE = Path("sources") / "example-source"
PUBLIC = "public"

# The store's two folders, in the plan's order per tier.
FOLDERS = ("data", "runs")

# The needles the tests plant, by kind, example values all and in no committed file: an email, a handle, a name with a composed accent, and a figure.
NEEDLES = {
    "email": "planted.reader@example.com",
    "handle": "planted-handle-7f3a",
    "name": "Planted \u00c9xample",
    "figure": "7f3a-figure-2b9c",
}

# A provenance phrase the tests plant, an example attribution line in no committed file: the kind the store's scan reads by name alone.
PHRASE = "drafted with the example assistant"

# A planter of one change under the store.
type Plant = Callable[[Path], None]


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The command over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(argv)
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()


def a_store(tmp_path: Path, tiers: tuple[str, ...] = TIER_NAMES) -> Path:
    """A scratch store at <tmp>/checkout/store, nothing beside it: under data/, a copy of the committed text tier per tier named, each with a sessions table of two rows.

    The public copy has no calibration folder, which the public tier never holds, and a
    continuations table, so the tiers differ.
    """

    store = tmp_path / "checkout" / "store"
    for tier in tiers:
        folder = store / "data" / tier
        shutil.copytree(TIER, folder)
        write_table(folder / SOURCE / SESSIONS_FILE, SESSIONS_TABLE, [TASK, SUBAGENT])
        if tier == PUBLIC:
            shutil.rmtree(folder / "calibration")
            write_table(
                folder / SOURCE / CONTINUATIONS_FILE,
                CONTINUATIONS_TABLE,
                [CONTINUATION],
            )

    return store


def with_session_text(text: str) -> Plant:
    """The public tier's sessions table rewritten with a third row whose first message carries the text."""

    def plant(store: Path) -> None:
        row = session_row(
            "example-source",
            [message("user", text), message("assistant", "Done.")],
            "session-0009",
            "example-model",
            12,
        )
        write_table(
            store / "data" / PUBLIC / SOURCE / SESSIONS_FILE,
            SESSIONS_TABLE,
            [TASK, SUBAGENT, row],
        )

    return plant


def with_continuation_text(text: str) -> Plant:
    """The public tier's continuations table rewritten with its one row's first checkpoint carrying the text."""

    def plant(store: Path) -> None:
        checkpoint = CONTINUATION.checkpoints[0].model_copy(update={"text": text})
        row = CONTINUATION.model_copy(
            update={"checkpoints": [checkpoint, *CONTINUATION.checkpoints[1:]]}
        )
        write_table(
            store / "data" / PUBLIC / SOURCE / CONTINUATIONS_FILE,
            CONTINUATIONS_TABLE,
            [row],
        )

    return plant


def needle_file(
    tmp_path: Path, needles: dict[str, str] = NEEDLES, name: str = "needles.jsonl"
) -> Path:
    """The typed needle file under tmp_path: one JSON line per needle, its id derived as the file's reader derives it."""

    path = tmp_path / name
    lines = [
        json.dumps({"id": needle_id(kind, value), "kind": kind, "value": value})
        for kind, value in needles.items()
    ]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    return path


def planned(store: Path) -> list[tuple[str, bytes]]:
    """Every file under the store as the plan lists it, by its store path with its bytes: per tier in the contract's order, the tier tree's files in path order, then its run archives'."""

    found = []
    for tier in TIER_NAMES:
        for folder in FOLDERS:
            root = store / folder / tier
            if not root.is_dir():
                continue

            files = sorted(
                (path for path in root.rglob("*") if path.is_file()),
                key=lambda path: path.relative_to(root).as_posix(),
            )
            found.extend(
                (
                    f"{folder}/{tier}/{path.relative_to(root).as_posix()}",
                    path.read_bytes(),
                )
                for path in files
            )

    return found


def place_of(store: Path, path: str) -> str:
    """The place a line names a store path by: a file under a source folder by the source's position among the tier's source folders in name order and the file's path within the folder, so no line carries a source's name; every other file by its path."""

    parts = path.split("/")
    if len(parts) >= 5 and parts[0] == "data" and parts[2] == "sources":
        folders = sorted(
            entry.name
            for entry in (store / parts[0] / parts[1] / "sources").iterdir()
            if entry.is_dir()
        )
        position = folders.index(parts[3]) + 1

        return f"{parts[0]}/{parts[1]}/sources: source {position} of {len(folders)}: {'/'.join(parts[4:])}"

    return path


def plan_lines(node: str, store: Path) -> list[str]:
    """The line per file a command prints over the store as it is: its place, its byte count and its sha256."""

    return [
        f"{node}: {place_of(store, path)}: {len(data)} byte(s), sha256 {hashlib.sha256(data).hexdigest()}"
        for path, data in planned(store)
    ]


def a_store_named(tmp_path: Path, name: str) -> Path:
    """The scratch store with the public tier's one source folder named `name` and every row's source field equal to it, the shape root check holds a tier to: what a source whose name is a needle looks like."""

    store = a_store(tmp_path)
    folder = store / "data" / PUBLIC / "sources"
    (folder / SOURCE.name).rename(folder / name)
    write_table(
        folder / name / SESSIONS_FILE,
        SESSIONS_TABLE,
        [row.model_copy(update={"source": name}) for row in (TASK, SUBAGENT)],
    )
    write_table(
        folder / name / CONTINUATIONS_FILE,
        CONTINUATIONS_TABLE,
        [CONTINUATION.model_copy(update={"source": name})],
    )

    return store


def entries_of(folder: Path) -> list[tuple[str, str]]:
    """Every entry under the folder by its path from it and kind, a symlink before anything else and never followed, so a test sees a tree left as it was."""

    kinds = []
    for entry in sorted(folder.rglob("*")):
        kind = "link" if entry.is_symlink() else "folder" if entry.is_dir() else "file"
        kinds.append((entry.relative_to(folder).as_posix(), kind))

    return kinds

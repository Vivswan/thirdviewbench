"""A tier in the store's layout, planted from build records for the tests of the draft's staging door: per source its source.yaml, LICENSE.md and sessions.parquet, one row per record as root build makes it, and tier.yaml made from the records' facts.

The tier so planted under tmp_path from the hand-written root-build records, the staging reading,
and a source's sessions table read back and rewritten.
"""

from collections.abc import Sequence
from pathlib import Path

from helpers.root import write_table

from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.root import Truncation
from thirdviewbench.contracts.store import (
    SESSIONS_FILE,
    TIER_FILE,
    SessionRow,
)
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.build.landing import tier_file_of
from thirdviewbench.data.build.build.records import row_of
from thirdviewbench.data.build.build.tier import counter_for
from thirdviewbench.data.build.folder.documents import (
    license_bytes,
    source_document,
    yaml_bytes,
)
from thirdviewbench.data.build.text.truncation import REFERENCE
from thirdviewbench.data.store import SESSIONS_TABLE, read_rows, write_rows
from thirdviewbench.workers import PACKAGE


def planted_tier(
    root: Path, records: Sequence[BuildRecord], truncation: Truncation = REFERENCE
) -> None:
    """The records under the root as the store holds them: per source its source.yaml, LICENSE.md and one row per record in sessions.parquet, each row the build's own for the record, and tier.yaml made from the records' facts."""

    sources = root / "sources"
    rows: dict[str, list[SessionRow]] = {}
    for record in records:
        folder = sources / record.source.name
        if not folder.exists():
            folder.mkdir(parents=True)
            (folder / "source.yaml").write_bytes(
                yaml_bytes(source_document(record.source))
            )
            (folder / "LICENSE.md").write_bytes(license_bytes(record.source))

        counter = counter_for(record.tier.tokenizer)
        rows.setdefault(record.source.name, []).append(
            row_of(record, counter, truncation)
        )

    for source, held in rows.items():
        write_table(sources / source / SESSIONS_FILE, SESSIONS_TABLE, held)

    facts = records[0].tier
    (root / TIER_FILE).write_bytes(yaml_bytes(tier_file_of(facts, None, truncation)))


DATA = PACKAGE / "tests" / "data"
RECORDS = DATA / "root-build" / "records.jsonl"
STAGING = Reading("staging")


def staged(tmp_path: Path) -> Path:
    """The tier in the store's layout under tmp_path/data, planted from the hand-written records."""

    root = tmp_path / "data" / "staging"
    root.parent.mkdir()
    planted_tier(
        root,
        [
            BuildRecord.model_validate_json(line)
            for line in RECORDS.read_bytes().splitlines()
        ],
    )

    return root


def table_path(root: Path, source: str) -> Path:
    """The source's sessions table."""

    return root / "sources" / source / SESSIONS_FILE


def rows_of(root: Path, source: str) -> list[SessionRow]:
    """The source's rows as stored, in file order."""

    return read_rows(table_path(root, source), SESSIONS_TABLE)


def rewrite_rows(root: Path, source: str, rows: list[SessionRow]) -> None:
    """The source's sessions table as the rows, through the store's writer."""

    write_rows(table_path(root, source), SESSIONS_TABLE, rows)

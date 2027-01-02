"""A tier in the store's layout, planted from build records for the tests of the draft's staging door: per source its source.yaml, LICENSE.md and sessions.parquet, one row per record as root build makes it, and tier.yaml made from the records' facts."""

from collections.abc import Sequence
from pathlib import Path

from helpers.root import write_table

from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.root import Truncation
from thirdviewbench.contracts.store import SESSIONS_FILE, TIER_FILE, SessionRow
from thirdviewbench.data.build.documents import (
    license_bytes,
    source_document,
    yaml_bytes,
)
from thirdviewbench.data.build.landing import tier_file_of
from thirdviewbench.data.build.records import row_of
from thirdviewbench.data.build.tier import counter_for
from thirdviewbench.data.build.truncation import REFERENCE
from thirdviewbench.data.store import SESSIONS_TABLE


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

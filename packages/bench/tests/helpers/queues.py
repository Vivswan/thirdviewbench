"""What the queue builder's test modules share: a staged tier with its session rows and unit vectors, and one build's options over the staging.

Beside them the pinned survey folder, the embedding model the hand-written vectors are filed under,
the example sources as private-tier sources, and the empty check report.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from helpers.root import message as lean_message
from helpers.root import session_row
from helpers.survey import CHATS, DATA, ISSUES, SCORED

from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    EmbeddingRow,
    SessionRow,
)
from thirdviewbench.data.build.queues import (
    QUOTAS,
    Options,
)
from thirdviewbench.data.store import (
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    write_rows,
)
from thirdviewbench.data.survey.sources.records import Origin
from thirdviewbench.data.survey.sources.registry import DOMAIN_WEIGHTS

# The embedding model every hand-written vector is filed under.
MODEL = "fast:example-embedding"

# The example sources as private-tier sources: the helpers' hand-made adapters under another registry's origin.
PRIVATE_DIR = Origin("example-dir", None)

EXAMPLES = {
    source.name: replace(source, origin=PRIVATE_DIR)
    for source in (ISSUES, SCORED, CHATS)
}

# A hand-written check report over the private staging dropping nothing, its cosine check run.
EMPTY_REPORT = {
    "root": "/example/staging/private",
    "tier": "private",
    "phase": "sessions",
    "near_duplicate": 0.9,
    "pairs_checked": True,
    "dropped": [],
}


def staged_row(
    source: str,
    upstream: str,
    raw_session_sha256: str | None,
    domain: str | None,
    text: str,
) -> SessionRow:
    """One hand-written session row for a staged session, over one user turn of `text` and one reply, its id the content hash of those, picked as `raw_session_sha256` when given."""

    return session_row(
        source,
        [lean_message("user", text), lean_message("assistant", "Done.")],
        upstream,
        "example/model-a",
        120,
        raw_session_sha256=raw_session_sha256,
        domain=domain,
        task_kind="example",
        language="python",
    )


def staged_vector(
    source: str, session: str, text: str, vector: list[float]
) -> EmbeddingRow:
    """One embedding row for a staged session under the tests' model, the vector as given and the text's digest as the row's."""

    return EmbeddingRow(
        source=source,
        session_sha256=session,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        embed_model=MODEL,
        input="human_and_assistant_turns",
        cut=False,
        tokens=10,
        vector=vector,
    )


def staged(
    root: Path, tier: str, survey: Path, names: list[str], width: int = 3
) -> dict[str, list[str]]:
    """A staged tier under root/tier from the pinned survey folders of the sources named: one session row and one unit vector per shortlisted run, the row's text its source id, so its id is a function of it; the sessions per source, in pick order."""

    sessions: dict[str, list[str]] = {}
    for position, name in enumerate(names):
        folder = root / tier / "sources" / name
        folder.mkdir(parents=True)
        picks = json.loads((survey / name / "shortlist.json").read_text())[
            "trajectory_candidates"
        ]["picks"]
        rows = {
            row["raw_session_sha256"]: row
            for row in map(
                json.loads, (survey / name / "summaries.jsonl").read_text().splitlines()
            )
        }
        staged_rows = []
        stored = []
        for offset, pick in enumerate(picks):
            row = rows[pick["raw_session_sha256"]]
            text = f"Task {row['source_id']}."
            staged_rows.append(
                staged_row(
                    name,
                    row["source_id"],
                    pick["raw_session_sha256"],
                    row.get("domain"),
                    text,
                )
            )
            session = staged_rows[-1].session_sha256
            angle = (position * 7 + offset * 3) % 11
            vector = [1.0, angle / 10, (10 - angle) / 10][:width] + [0.0] * max(
                0, width - 3
            )
            stored.append(staged_vector(name, session, text, vector))
            sessions.setdefault(name, []).append(session)
        write_rows(folder / SESSIONS_FILE, SESSIONS_TABLE, staged_rows)
        write_rows(folder / EMBEDDINGS_FILE, EMBEDDINGS_TABLE, stored)

    return sessions


def survey_folder(tmp_path: Path, names: list[str]) -> Path:
    """A survey folder holding the pinned outputs of the sources named, copied."""

    folder = tmp_path / "survey"
    for name in names:
        (folder / name).mkdir(parents=True)
        for file in ("shortlist.json", "summaries.jsonl"):
            (folder / name / file).write_bytes((DATA / name / file).read_bytes())

    return folder


def options_of(
    tmp_path: Path,
    tiers: list[Path],
    survey: Path,
    report: Path | list[Path],
    sources: Mapping[str, object],
) -> Options:
    """One build's options over the staging, the artifact under tmp_path."""

    return Options(
        tiers=tiers,
        survey=survey,
        reports=tuple(report) if isinstance(report, list) else (report,),
        sources=sources,
        quotas=QUOTAS,
        domain_weights=DOMAIN_WEIGHTS,
        out=tmp_path / "queues.json",
    )

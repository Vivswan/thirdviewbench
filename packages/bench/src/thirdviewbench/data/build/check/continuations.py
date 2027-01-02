"""The continuations gate: every continuation row against the session it summarises, its trajectory's facts and the tier file's continuation spec, by the fill's own reading of a current row, so a row root continue would write again is a line here.

The covered line ends with the measurement column read back: per compactor, the largest count
ratio the landed posts measured, the provider's prompt count over the tier's count of the same
request, beside the cap table's figure for the model, so the table is held against the data at a
glance.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import BaseModel

from thirdviewbench.contracts.root import WINDOW_CAPS, cap_key
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    TASKS_FILE,
    Checkpoint,
    ContinuationRow,
    TaskRow,
)
from thirdviewbench.data.build.check.records import (
    CONTINUATIONS,
    Outcome,
    Tables,
    earlier_row,
)
from thirdviewbench.data.build.check.tier_file import declared_of
from thirdviewbench.data.build.continuations import (
    NO_FACTS,
    Facts,
    facts_of,
    stale_fields,
)
from thirdviewbench.data.build.listing import Listing, Relative

# How a file of continuations stands with no spec in tier.yaml to hold its rows' prompts to, how the rows stand with no tier.yaml read to hold them to, and how the gate stands with no continuations file under sources/.
NO_SPEC = "tier.yaml pins no continuation spec"
NO_TIER_FILE = "no tier.yaml read to hold them to"
NO_FILE = "no continuations file under sources/"

# How the covered line opens the measured ratios, and how a compactor the cap table lacks is named, by its position among those.
RATIOS = "largest count ratio, the provider's over the tier's"
OUTSIDE = "outside the cap table"


@dataclass
class Measured:
    """What one compactor's posts measured: the largest provider count over the tier's count of the same request, over the posts whose replies reported a count, and the posts whose replies reported none."""

    largest: float | None = None
    posts: int = 0
    unreported: int = 0

    def add(self, checkpoint: Checkpoint) -> None:
        """Count the checkpoint's post: its ratio when the provider reported a count, else one more unreported."""

        if checkpoint.provider_tokens is None:
            self.unreported += 1
            return

        ratio = checkpoint.provider_tokens / checkpoint.posted_tokens
        self.posts += 1
        if self.largest is None or ratio > self.largest:
            self.largest = ratio

    def figures(self) -> str:
        """The figures as the line says them: the largest ratio over its posts, or that no post measured one, and the unreported posts when there are any."""

        words = "no post measured"
        if self.largest is not None:
            words = f"{self.largest:.4f} over {self.posts} post(s)"
        if self.unreported:
            words = f"{words}, {self.unreported} unreported"

        return words


def measured_by_key(
    rows: Iterable[ContinuationRow],
) -> dict[str | None, dict[str, Measured]]:
    """Per cap table key, and under None for the compactors the table lacks, what each compactor's posts measured by the model id after its group's name; the table key a gateway-prefixed id matches merges it with the plain id."""

    measured: dict[str | None, dict[str, Measured]] = {}
    for row in rows:
        model_id = row.compactor_model.partition(":")[2]
        under = measured.setdefault(cap_key(model_id), {})
        entry = under.setdefault(model_id, Measured())
        for checkpoint in row.checkpoints:
            entry.add(checkpoint)

    return measured


def merged(entries: Iterable[Measured]) -> Measured:
    """The entries as one: the largest of their ratios, their posts and their unreported posts summed."""

    whole = Measured()
    for entry in entries:
        whole.posts += entry.posts
        whole.unreported += entry.unreported
        if entry.largest is not None and (
            whole.largest is None or entry.largest > whole.largest
        ):
            whole.largest = entry.largest

    return whole


def ratio_words(rows: Iterable[ContinuationRow]) -> str:
    """The measured ratios as the covered line carries them, empty with no row.

    Each compactor the cap table holds is named by the table's own key, in the table's order, its
    figures with the table's figure beside them; each compactor the table lacks by its position
    among those, sorted by id, never by its id.
    """

    measured = measured_by_key(rows)
    parts = []
    for key, cap in WINDOW_CAPS.items():
        under = measured.get(key)
        if under is None:
            continue

        table = "unmeasured" if cap.ratio is None else f"{cap.ratio.figure:.4f}"
        parts.append(f"{key} {merged(under.values()).figures()}, table {table}")

    outside = measured.get(None, {})
    for position, model_id in enumerate(sorted(outside), 1):
        name = f"model {position} of {len(outside)} {OUTSIDE}"
        parts.append(f"{name} {outside[model_id].figures()}")

    if not parts:
        return ""

    return f"; {RATIOS}: {'; '.join(parts)}"


def facts_held(
    listing: Listing,
    tables: Tables,
    source: str,
    trajectories: list[TaskRow] | None,
) -> dict[str, Facts] | None:
    """The trajectory facts of the source's sessions by session id, what a row's facts hash is held to, a session with no trajectory held to none.

    None, the hashes held to nothing, when the source's tasks file is there and the reader
    refused it, which the layout names.
    """

    if trajectories is None and tables.table_path(source, TASKS_FILE) in listing.files:
        return None

    return facts_of(trajectories or [])


def continuations(
    listing: Listing,
    records: dict[Relative, BaseModel],
    tables: Tables,
) -> Outcome:
    """Every continuation row against the tier and tier.yaml: one row per session, its session stored under its source, and each row current by the fill's reading of its three hashes and its style; the covered line ends with the measured count ratios.

    Skipped, and said, with no continuations file under sources/; a file the reader refused is the
    layout's line, counted among the files here with no rows read from it. A file of rows under a
    tier.yaml that pins no spec is one line per file; with no tier.yaml read, the file missing or
    refused, which the layout names, the rows' prompt hashes are held to nothing and the line says
    so; a source whose tasks file the reader refused holds its rows' facts hashes to nothing.
    A session stored nowhere compares with nothing past its own line.
    """

    files = listing.files_matching(CONTINUATIONS)
    if not files:
        return Outcome("continuations", f"skipped, {NO_FILE}", [])

    declared = declared_of(records)
    spec = declared.continuations if declared is not None else None
    held = tables.held()
    problems = []
    count = 0
    sources = 0
    read: list[ContinuationRow] = []
    for source, held_tables in tables.by_source.items():
        rows = held_tables.continuations
        if rows is None:
            continue

        sources += 1
        count += len(rows)
        read.extend(rows)
        relative = tables.table_path(source, CONTINUATIONS_FILE)
        if rows and declared is not None and spec is None:
            problems.append(f"{relative}: {len(rows)} row(s) and {NO_SPEC}")

        facts = facts_held(listing, tables, source, held_tables.tasks)
        first_row: dict[str, int] = {}
        for number, row in enumerate(rows, 1):
            place = f"{relative}: row {number}"
            earlier = earlier_row(first_row, row.session_sha256, number)
            if earlier is not None:
                problems.append(f"{place}: repeats the session of row {earlier}")
                continue

            session = held.get((source, row.session_sha256))
            if session is None:
                problems.append(f"{place}: names a session its source lacks")
                continue

            held_facts = None
            if facts is not None:
                held_facts = facts.get(row.session_sha256, NO_FACTS)

            problems.extend(
                f"{place}: {words}"
                for words in stale_fields(row, session.session_model, spec, held_facts)
            )

    standing = "against the tier file's spec"
    if declared is None:
        standing = NO_TIER_FILE
    elif spec is None:
        standing = NO_SPEC
    covered = (
        f"{count} continuation(s) under {sources} source(s) in {len(files)} file(s), "
        f"{standing}{ratio_words(read)}"
    )

    return Outcome("continuations", covered, problems)

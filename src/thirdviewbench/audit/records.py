"""The records file: records.jsonl read back, the turns it already holds, and the counts over it."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from thirdviewbench.audit.known import KnownPair, recall_of
from thirdviewbench.audit.questions import LEAVES, RESTATED, hits
from thirdviewbench.contracts.audit import AuditRecord, Call, Counts, Run, View


def read_records(path: Path) -> list[AuditRecord]:
    """Every record of records.jsonl, in file order, an empty list when the file is not there yet."""

    if not path.exists():
        return []

    with path.open(encoding="utf-8") as file:
        return [
            AuditRecord.model_validate_json(line) for line in file if line.strip() != ""
        ]


def done_turns(records: Sequence[AuditRecord]) -> dict[str, set[str]]:
    """Per session id, the uuids of the turns that have a record."""

    uuids: defaultdict[str, set[str]] = defaultdict(set)
    for record in records:
        uuids[record.session_id].add(record.uuid)

    return dict(uuids)


def calls_of(record: AuditRecord) -> dict[View, Call]:
    """The calls the record holds, by view in call order: one under --views find, two under text, three under both."""

    views: dict[View, Call | None] = {
        "find": record.find,
        "second_view": record.second_view,
        "third_view": record.third_view,
    }

    return {view: call for view, call in views.items() if call is not None}


def question_version_of(record: AuditRecord) -> str:
    """The question version every call of the record was asked under.

    Raises:
        ValueError: the record's calls disagree, which the audit never writes.
    """

    versions = sorted({call.question_version for call in calls_of(record).values()})
    if len(versions) != 1:
        raise ValueError(
            f"record {record.session_id} {record.uuid} carries the question versions "
            f"{', '.join(versions)} across its calls"
        )

    return versions[0]


def counts_of(
    records: Sequence[AuditRecord],
    threshold: float,
    known: Sequence[KnownPair] | None,
    tokenizer: str,
    uncovered: Sequence[str],
    run: Run,
) -> Counts:
    """The counts over the records, every one written under `threshold` and `tokenizer`, with the recall check when known pairs were given, the positives no saved copy holds, and the run that wrote the last of them."""

    calls = [call for record in records for call in calls_of(record).values()]

    hit_counts = dict.fromkeys([*LEAVES, RESTATED], 0)
    for record in records:
        for name in hits(record.find.answers, threshold):
            hit_counts[name] += 1

    return Counts(
        sessions=len({record.session_id for record in records}),
        turns=len(records),
        calls=len(calls),
        input_tokens=sum(call.input_tokens or 0 for call in calls),
        output_tokens=sum(call.output_tokens or 0 for call in calls),
        positives=sum(record.positive for record in records),
        leaves={name: hit_counts[name] for name in LEAVES},
        restated_rule=hit_counts[RESTATED],
        recall=recall_of(known, records) if known is not None else None,
        tokenizer=tokenizer,
        threshold=threshold,
        uncovered=list(uncovered),
        run=run,
    )

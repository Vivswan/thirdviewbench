"""The records file: records.jsonl read back, one standing record per turn, the turns it already holds with the window after each, and the counts over it."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.contracts.audit import (
    AfterSpan,
    Answered,
    AuditRecord,
    Chosen,
    Copy,
    Counts,
    FailedTurn,
    Run,
    Voided,
)
from thirdviewbench.contracts.calibration import UnitReason
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.questions import (
    FIX_AI,
    ClassName,
    Name,
    QuestionSection,
)
from thirdviewbench.contracts.refusal import Place, RefusalError, refuse
from thirdviewbench.contracts.sessions import Sha256
from thirdviewbench.data.audit.call.questions import chosen, hits
from thirdviewbench.data.audit.walk.known import KnownPair, recall_of
from thirdviewbench.data.audit.walk.walk import extends
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.refused import FileRefusalError, why
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_there, regular_bytes

# One line of records.jsonl as read: a record or a voiding.
type Line = AuditRecord | Voided


class Source(NamedTuple):
    """What a records file was asked under: the questions file's sha256, the set of record's or a candidate's, and the prompts file's sha256, the lines around the questions."""

    questions_sha256: Sha256
    prompts_sha256: Sha256


class Evidence(NamedTuple):
    """What the run's end found of its evidence, as counts.json carries it: the uuids of the positive turns no copy holds, and the copies the positives rest on."""

    uncovered: list[str]
    copies: list[Copy]


def after_span(record: AuditRecord) -> AfterSpan:
    """The window after the record's turn as the record carries it: the fingerprint a rerun compares against the log."""

    return AfterSpan(
        blocks_after=record.blocks_after,
        after_closed=record.after_closed,
        after_hash=record.after_hash,
    )


def voided_of(failed: FailedTurn, source: Source, code: RunCode) -> Voided:
    """The line that retires the records a turn's failed audit of a grown window voided, under the source the audit asked under and the code it ran under.

    Raises:
        ValueError: the failure retired no record, so there is nothing to void.
    """

    if not failed.voided:
        raise ValueError("a failure that retired no record voids nothing")

    return Voided(
        kind="voided",
        session_id=failed.session_id,
        path=failed.path,
        turn_index=failed.turn_index,
        uuid=failed.uuid,
        questions_sha256=source.questions_sha256,
        prompts_sha256=source.prompts_sha256,
        retired=list(failed.voided),
        code=code,
    )


def source_of(line: Line) -> Source:
    """What the line was asked under: the record's questions file and prompts file, or the voided audit's."""

    return Source(line.questions_sha256, line.prompts_sha256)


def line_of(number: int, line: bytes, path: Path) -> Line:
    """One line of records.jsonl under its contract: parsed to a document, validated under the kind its `kind` names, a record's unless it says voided.

    Raises:
        FileRefusalError: the line is no JSON or is outside its contract, one line naming the file by its name, the line number, the place by position and the kind, never the line's text.
    """

    where = f"{path.name}:{number}"
    try:
        written = loaded_json(line)
    except JsonLineError as error:
        refuse(FileRefusalError(f"{where}: {error}"))

    kind = (
        Voided
        if isinstance(written, dict) and written.get("kind") == "voided"
        else AuditRecord
    )
    try:
        return validated(written, kind)
    except RefusalError as error:
        refuse(FileRefusalError(f"{where}: {error}"))


def read_lines(path: Path) -> list[Line]:
    """Every line of records.jsonl, records and voidings, in file order, an empty list when the file is not there yet. Every line names its source, the questions file and the prompts file.

    Raises:
        ValueError: the file cannot be read, or a line is no JSON or is outside the contract, one line naming the file by its name and the line number.
    """

    if not is_there(path):
        return []

    try:
        data = regular_bytes(path)
    except OSError as error:
        refuse(ValueError(f"{path.name}: {why(error)}"))

    return [line_of(number, line, path) for number, line in lines_of(data)]


def standing_of(records: Sequence[AuditRecord]) -> AuditRecord:
    """The record that stands among a turn's: the one no other strictly extends, the later line among those."""

    standing = records[0]
    for record in records[1:]:
        if not extends(after_span(standing), after_span(record)):
            standing = record

    return standing


def standing_records(lines: Sequence[Line]) -> list[AuditRecord]:
    """Every turn's standing record among the lines, per source, in order of first appearance.

    The audit appends, never rewrites. A record landing retires every earlier record of its turn
    whose window its own strictly extends, for good: the retirement is the retired record's, so
    the voiding of the record that retired it brings nothing back. A voiding line retires the
    records of its turn before it whose windows it names. Among a turn's records not retired,
    the one of the longest window stands: one that strictly extends the others, else the later
    line. A turn's records under two sources, two questions files of one version concatenated
    for a report, never collapse: each source keeps its own.
    """

    kept: dict[tuple[str, str, Source], list[AuditRecord]] = {}
    for line in lines:
        key = (line.session_id, line.uuid, source_of(line))
        if isinstance(line, Voided):
            retired = line.retired
            kept[key] = [r for r in kept.get(key, []) if after_span(r) not in retired]
            continue

        window = after_span(line)
        kept[key] = [r for r in kept.get(key, []) if not extends(window, after_span(r))]
        kept[key].append(line)

    return [standing_of(records) for records in kept.values() if records]


def read_records(path: Path) -> list[AuditRecord]:
    """Every turn's standing record from records.jsonl, per source, an empty list when the file is not there yet."""

    return standing_records(read_lines(path))


def windows_by_turn(lines: Sequence[Line]) -> dict[tuple[str, str], list[AfterSpan]]:
    """Per turn, the window of every record line in the file, in file order, each once, less the windows a voiding line retired: what a failed audit of a longer window voids among.

    A record retired by a landing is named too, one retired by a voiding never again.
    """

    windows: dict[tuple[str, str], list[AfterSpan]] = {}
    for line in lines:
        turn = (line.session_id, line.uuid)
        kept = windows.setdefault(turn, [])
        if isinstance(line, Voided):
            windows[turn] = [window for window in kept if window not in line.retired]
            continue

        window = after_span(line)
        if window not in kept:
            kept.append(window)

    return windows


def done_turns(records: Sequence[AuditRecord]) -> dict[str, dict[str, AfterSpan]]:
    """Per session id, the turns that have a standing record, by uuid, each with the window after it as recorded."""

    done: dict[str, dict[str, AfterSpan]] = {}
    for record in records:
        done.setdefault(record.session_id, {})[record.uuid] = after_span(record)

    return done


def last_recorded(records: Sequence[AuditRecord]) -> dict[str, set[str]]:
    """Per session id, the uuids of the turns recorded at the highest turn_index: the last recorded turn in log order, every copy's own where divergent copies each left a record there.

    The reader numbers a copy's turns monotonically in log order, so the anchor is the recorded
    turn order, whatever the figures: a copy is then held to the uuid it carries among them.
    """

    last: dict[str, tuple[int, set[str]]] = {}
    for record in records:
        index, uuids = last.setdefault(record.session_id, (record.turn_index, set()))
        if record.turn_index > index:
            last[record.session_id] = (record.turn_index, {record.uuid})
        elif record.turn_index == index:
            uuids.add(record.uuid)

    return {session_id: uuids for session_id, (_, uuids) in last.items()}


def require_offered(
    answers: Mapping[str, Answered],
    offer: Mapping[str, Mapping[str, object]],
    at: Place,
) -> None:
    """Refuse a stored class outside what its question offers, the chosen one or any the probabilities weigh, by the answer's place in the record, before any count reads it.

    The fix question's classes, the blocks after the turn, are the record's own contract's.

    Raises:
        ValueError: a chosen or weighed class its question never offers, or a class chosen for no choice question of the set.
    """

    for number, (name, answer) in enumerate(answers.items(), 1):
        if name == FIX_AI or not isinstance(answer, Chosen):
            continue

        classes = {answer.choice, *answer.probabilities}
        if not classes <= set(offer.get(name, ())):
            raise ValueError(
                f"{at}: answer {number}: {UnitReason.CLASS_OFF_THE_QUESTION}"
            )


def choice_counts(
    records: Sequence[AuditRecord], threshold: float, find: QuestionSection
) -> dict[str, dict[str, int]]:
    """Per choice question of the find call's first request, per class the set offers, in the set's order, the turns whose find call chose it at the threshold.

    Zero throughout for an empty audit or a question refused everywhere; the fix question, which
    names the blocks of one unit, is left out.
    """

    counts: dict[Name, dict[ClassName, int]] = {
        name: dict.fromkeys(classes, 0)
        for name, classes in find.choices.items()
        if name != FIX_AI
    }
    for record in records:
        for name, classes in counts.items():
            picked = chosen(record.find.answers, name, threshold)
            if picked is not None:
                classes[picked] += 1

    return counts


def counts_of(
    records: Sequence[AuditRecord],
    threshold: float,
    known: Sequence[KnownPair] | None,
    tokenizer: str,
    evidence: Evidence,
    store: str,
    run: Run,
    find: QuestionSection,
) -> Counts:
    """The counts over the records, every one written under `threshold` and `tokenizer`, and the run that wrote the last of them.

    The recall check comes when known pairs were given, `evidence` is what the run's end found,
    the positives no copy holds and the copies the positives rest on, `store` the store as given,
    the hits are read by the run's measured leaves, and the choice counts by the find section's
    choice questions and classes.
    """

    calls = [record.find for record in records]
    measured = run.measured["find"]

    hit_counts = dict.fromkeys(measured.leaves, 0)
    for record in records:
        for name in hits(record.find.answers, measured, threshold):
            hit_counts[name] += 1

    return Counts(
        sessions=len({record.session_id for record in records}),
        turns=len(records),
        calls=sum(call.requests for call in calls),
        input_tokens=sum(call.input_tokens or 0 for call in calls),
        output_tokens=sum(call.output_tokens or 0 for call in calls),
        positives=sum(record.positive for record in records),
        leaves=hit_counts,
        choices=choice_counts(records, threshold, find),
        recall=recall_of(known, records) if known is not None else None,
        tokenizer=tokenizer,
        threshold=threshold,
        uncovered=list(evidence.uncovered),
        copies=list(evidence.copies),
        store=store,
        run=run,
    )

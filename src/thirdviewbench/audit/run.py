"""The audit pass: the sessions under the paths, each turn's calls through the classify and render workers, one record per turn appended as it completes."""

import hashlib
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import Literal

from thirdviewbench.audit.known import KnownPair
from thirdviewbench.audit.questions import QUESTION_VERSION, View, positive, questions
from thirdviewbench.audit.records import counts_of, done_turns, read_records
from thirdviewbench.audit.tokens import Tokenizer, reference_tokenizer
from thirdviewbench.audit.walk import Session, Unit, walk
from thirdviewbench.contracts.audit import (
    AuditRecord,
    Call,
    Counts,
    Plan,
    Rendered,
    ThirdView,
)
from thirdviewbench.contracts.classify import (
    Answer,
    Classification,
    ClassifyRequest,
    PredicateAnswer,
)
from thirdviewbench.contracts.render import Render, RenderRequest
from thirdviewbench.workers import SCRIPTS, run_worker

# The Copilot gateway's id for GPT-6 Luna Decisions. OpenAI's own API names the model gpt-6-luna.
DEFAULT_MODEL = "gpt-6-luna-decisions"

# Kept low: the reader confirms every positive, and a miss costs more than an extra.
DEFAULT_THRESHOLD = 0.5

# The page height up to which the full page goes with the first screen: a cutoff chosen pending the first real run.
FULL_PAGE_LIMIT = 2048

# The calls per --views value, in the order asked.
VIEWS: dict[str, tuple[View, ...]] = {
    "text": ("find", "second_view"),
    "both": ("find", "second_view", "third_view"),
}

Views = Literal["text", "both"]


@dataclass(frozen=True)
class Workers:
    """The three worker scripts. The tests put stand-ins here."""

    sessions: Path = SCRIPTS / "sessions.mts"
    classify: Path = SCRIPTS / "classify.mts"
    render: Path = SCRIPTS / "render.mts"


@dataclass(frozen=True)
class Options:
    """One run's command line, with the two dependencies a test replaces."""

    paths: Sequence[Path]
    out: Path
    known: Sequence[KnownPair] | None = None
    model: str = DEFAULT_MODEL
    threshold: float = DEFAULT_THRESHOLD
    limit: int | None = None
    views: Views = "both"
    workers: Workers = Workers()
    tokenizer: Tokenizer = field(default_factory=reference_tokenizer)


def records_path(out: Path) -> Path:
    """Where the records go under --out."""

    return out / "records.jsonl"


def existing(options: Options) -> list[AuditRecord]:
    """records.jsonl as it stands, refused when it was written under another tokenizer or threshold: those are a new --out."""

    records = read_records(records_path(options.out))
    for record in records:
        if (record.tokenizer, record.threshold) == (
            options.tokenizer.name,
            options.threshold,
        ):
            continue

        raise ValueError(
            f"{records_path(options.out)} was written with the tokenizer {record.tokenizer} under "
            f"the threshold {record.threshold}, not {options.tokenizer.name} under "
            f"{options.threshold}: a new tokenizer or threshold is a new --out"
        )

    return records


def pending(
    options: Options, done: dict[str, set[str]], sources: dict[str, Path]
) -> Iterator[Session]:
    """The sessions a run audits: those with a turn left, in walk order, every copy of the first --limit session ids among them.

    Every turn walked, selected or not, goes into `sources` with a log that holds it, for the copies
    the run ends with.
    """

    selected: set[str] = set()
    for session in walk(options.paths, options.workers.sessions, done):
        for turn in session.turns:
            sources.setdefault(turn.uuid, session.path)

        if not session.units:
            continue

        if session.id not in selected and len(selected) == options.limit:
            continue

        selected.add(session.id)
        yield session


def images_of(render: Render) -> list[str]:
    """The first screen, and the full page when it is taller and within the cutoff."""

    images = [render.first_screen]
    if render.first_screen_height < render.page_height <= FULL_PAGE_LIMIT:
        images.append(render.full_page)

    return images


def third_view_state(images: Sequence[str]) -> dict[str, str]:
    """The third view's state, naming what the images attached are. The questions ask about "this reply"."""

    if len(images) == 1:
        return {"reply": "rendered in the attached image: the first screen"}

    return {
        "reply": "rendered in the two attached images: the first screen, then the full page"
    }


def request_of(unit: Unit, render: Render | None, view: View) -> ClassifyRequest:
    """The classify request of one view: find sees the reply and the turn, the second view the reply, the third the images."""

    if view == "find":
        state = {"reply": unit.reply, "turn": unit.turn.text}
        return ClassifyRequest(state=state, questions=questions(view))

    if view == "second_view":
        return ClassifyRequest(state={"reply": unit.reply}, questions=questions(view))

    if render is None:
        raise ValueError("the third view asks about a render, and the reply has none")

    images = images_of(render)
    return ClassifyRequest(
        state=third_view_state(images), images=images, questions=questions(view)
    )


def requests_of(
    units: Sequence[Unit], renders: Sequence[Render | None], views: Sequence[View]
) -> Iterator[ClassifyRequest]:
    """Every call of the session in order: each unit's views, one after the other."""

    for unit, render in zip(units, renders, strict=True):
        for view in views:
            yield request_of(unit, render, view)


def rendered(units: Sequence[Unit], options: Options) -> list[Render]:
    """Every unit's reply through the render worker, which serves a reply already under renders/ from there."""

    out = str(options.out / "renders")
    requests = (RenderRequest(text=unit.reply) for unit in units)

    return list(run_worker(options.workers.render, ["--out", out], requests, Render))


def probability_of(answer: Answer) -> float | None:
    """The probability of yes, None for a refusal. A choice answer never comes back for a yes-or-no question."""

    if isinstance(answer, PredicateAnswer):
        return answer.probability

    return None


def call_of(classification: Classification) -> Call:
    """The record's view of one classification: its route, its usage, its probabilities."""

    return Call(
        requested_model=classification.requested_model,
        model=classification.model,
        backend=classification.backend,
        question_version=QUESTION_VERSION,
        input_tokens=classification.input_tokens,
        output_tokens=classification.output_tokens,
        answers={
            name: probability_of(answer)
            for name, answer in classification.answers.items()
        },
    )


def third_view_of(
    classification: Classification | None, render: Render | None
) -> ThirdView | None:
    """The record's view of the third call, the call and the render its images came from. None when the call was not made."""

    if classification is None or render is None:
        return None

    return ThirdView(
        **call_of(classification).model_dump(),
        rendered=Rendered(
            text_hash=render.text_hash,
            settings_hash=render.settings_hash,
            page_height=render.page_height,
            full_page_sent=len(images_of(render)) == 2,
        ),
    )


def record_of(
    unit: Unit,
    render: Render | None,
    calls: dict[View, Classification],
    options: Options,
) -> AuditRecord:
    """One turn's record from its calls."""

    find = call_of(calls["find"])

    return AuditRecord(
        session_id=unit.turn.session_id,
        path=unit.turn.path,
        turn_index=unit.turn.turn_index,
        uuid=unit.turn.uuid,
        timestamp=unit.turn.timestamp,
        reply_tokens=options.tokenizer.count(unit.reply),
        tokenizer=options.tokenizer.name,
        reply_turns_back=unit.turns_back,
        find=find,
        second_view=call_of(calls["second_view"]),
        third_view=third_view_of(calls.get("third_view"), render),
        threshold=options.threshold,
        positive=positive(find.answers, options.threshold),
    )


def audit_session(session: Session, options: Options) -> Iterator[AuditRecord]:
    """The session's records, one per unit as its calls complete: rendered first, then classified in one worker run."""

    views = VIEWS[options.views]
    renders: Sequence[Render | None] = [None] * len(session.units)
    if "third_view" in views:
        renders = rendered(session.units, options)

    classifications = run_worker(
        options.workers.classify,
        ["--model", options.model],
        requests_of(session.units, renders, views),
        Classification,
    )
    per_unit = batched(classifications, len(views), strict=True)

    for unit, render, calls in zip(session.units, renders, per_unit, strict=True):
        yield record_of(unit, render, dict(zip(views, calls, strict=True)), options)


def copy_name(session_id: str, content: bytes) -> str:
    """<session_id>-<first 8 of the content's sha256>.jsonl: identical copies share one name, divergent ones sit side by side."""

    return f"{session_id}-{hashlib.sha256(content).hexdigest()[:8]}.jsonl"


def ensure_copy(path: Path, session_id: str, out: Path) -> Path:
    """The log's bytes under sessions/ by their own name, written once. A grown log takes a new name beside its earlier snapshot, and a copy that stops short leaves nothing behind.

    Returns:
        The copy's path, whether it was there already or written now.
    """

    content = path.read_bytes()
    destination = out / "sessions" / copy_name(session_id, content)
    if destination.exists():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    try:
        partial.write_bytes(content)
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    return destination


def uuids_in(path: Path) -> set[str]:
    """The uuids of a log's records, a saved copy's included.

    Each line is decoded on its own, so a line that is not UTF-8 JSON, the cut last line of a live log
    or of its copy, carries none, as the sessions worker has it.
    """

    uuids: set[str] = set()
    with path.open("rb") as file:
        for raw in file:
            try:
                record = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue

            if isinstance(record, dict) and isinstance(record.get("uuid"), str):
                uuids.add(record["uuid"])

    return uuids


def covered(out: Path) -> set[str]:
    """Every turn uuid some saved copy under sessions/ holds. A sessions/ that cannot be listed is refused, never read as empty."""

    folder = out / "sessions"
    if not folder.exists():
        return set()

    copies = sorted(entry for entry in folder.iterdir() if entry.suffix == ".jsonl")
    return set().union(*(uuids_in(copy) for copy in copies))


def cover_positives(
    records: Sequence[AuditRecord], sources: dict[str, Path], out: Path
) -> list[str]:
    """Save a copy for every positive turn no saved copy holds, from a log of this run's walk that holds it.

    Returns:
        The uuids of the positive turns no saved copy and no current log holds, in record order.
    """

    held = covered(out)
    uncovered: list[str] = []
    for record in records:
        if not record.positive or record.uuid in held:
            continue

        source = sources.get(record.uuid)
        if source is None:
            uncovered.append(record.uuid)
            continue

        held |= uuids_in(ensure_copy(source, record.session_id, out))

    return uncovered


def plan(options: Options) -> Plan:
    """Walk the paths and count what a run would do, by session id, sending nothing and writing nothing."""

    done = done_turns(existing(options))
    turn_ids: dict[str, set[str]] = {}
    unit_counts: dict[str, int] = {}
    for session in walk(options.paths, options.workers.sessions, done):
        turn_ids.setdefault(session.id, set()).update(
            turn.uuid for turn in session.turns
        )
        if not session.units:
            continue

        unit_counts[session.id] = unit_counts.get(session.id, 0) + len(session.units)
        done.setdefault(session.id, set()).update(
            unit.turn.uuid for unit in session.units
        )

    selected = list(unit_counts)[: options.limit]
    units = sum(unit_counts[session_id] for session_id in selected)

    return Plan(
        sessions=len(turn_ids),
        done=len(turn_ids) - len(unit_counts),
        selected=len(selected),
        turns=sum(len(turn_ids[session_id]) for session_id in selected),
        units=units,
        calls=units * len(VIEWS[options.views]),
    )


def audit(options: Options) -> Counts:
    """Audit the pending sessions, appending each turn's record as it completes, then write and return the counts over every record.

    When the run ends, every positive turn's uuid is held by a saved copy under sessions/: a positive no
    copy holds yet is copied from a log of this run's walk that holds it, and one no log holds either
    is listed in the counts and on stderr. counts.json is gone while the records are being extended, so
    a failed run leaves no stale counts beside them.

    Raises:
        ValueError: records.jsonl was written under another tokenizer or threshold.
        WorkerError: a worker failed, with the records appended before it standing for a rerun to resume after.
    """

    records = existing(options)
    done = done_turns(records)
    options.tokenizer.load()

    options.out.mkdir(parents=True, exist_ok=True)
    (options.out / "counts.json").unlink(missing_ok=True)
    path = records_path(options.out)

    sources: dict[str, Path] = {}
    with path.open("a", encoding="utf-8") as sink:
        for number, session in enumerate(pending(options, done, sources), 1):
            positives = 0
            for record in audit_session(session, options):
                sink.write(record.model_dump_json() + "\n")
                sink.flush()
                done.setdefault(record.session_id, set()).add(record.uuid)
                if record.positive:
                    positives += 1

            print(
                f"session {number}: {len(session.units)} turns, {positives} positive",
                file=sys.stderr,
            )

    written = read_records(path)
    uncovered = cover_positives(written, sources, options.out)
    if uncovered:
        print(
            f"{len(uncovered)} positive turn(s) with no saved copy: {' '.join(uncovered)}",
            file=sys.stderr,
        )

    counts = counts_of(
        written, options.threshold, options.known, options.tokenizer.name, uncovered
    )
    (options.out / "counts.json").write_text(
        counts.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    return counts

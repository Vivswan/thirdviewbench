"""The rounds log, rounds.jsonl under the loop's root: one line per round, append-only under an exclusive lock.

Each line is the round's checkpoint with the sha256 of its selection, of every picked candidate
file and of its Tune and Val runs, bound to the loop and the round; and the stopping it enforces,
the find section frozen after three consecutive rejected rounds or five rounds, never lifted.

Reads: the log under the RoundRecord model, every line of this loop, rounds consecutive from
1, and on every read the walk from Round 0 that re-derives each round from its hashed records:
the selection re-read and its pick, scores, runs and advance matched; the gate re-read, its
summary and its word matched, the outcome what the word gives; the incumbent after and the
Tune_score it is held to carried forward, that score the candidate's own less its KL term on an
acceptance, since the incumbent never pays one. Writes: `append` adds one line while holding
the file's lock across the check and the write, and nothing else writes the file. Claims: the
find section's status is read from the open rounds it played, so a freeze holds as long as the
log does; a selection enters the log only when every candidate in it carries a passing
validation of the find section and the round against the round's canonical bundle, its incumbent
is the log's by sha256 with the pinned Tune runs and score, and its characters are the loop's; a
verdict enters only when it names this loop, round, the find section and pick, its incumbent
runs are the pinned ones, its incumbent and baseline readings are, figure for figure, the hashed
records' it pins them in, its Round-0 figures are Round 0's, and the validation it names is the
selection's.
"""

import fcntl
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.contracts.refusal import (
    Place,
    field_place,
    line_place,
    named_place,
    refuse,
    round_place,
)
from thirdviewbench.contracts.tune.brief import Bundle, Validation
from thirdviewbench.contracts.tune.gate import (
    GateSummary,
    GateVerdict,
    Selection,
    TuneEntry,
)
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.loop import Loop, Round0
from thirdviewbench.contracts.tune.rounds import (
    RoundRecord,
    SectionRound,
    SectionStatus,
)
from thirdviewbench.contracts.tune.score import ValScore
from thirdviewbench.contracts.tune.words import ERROR_TABLE_FILE, TuneReason
from thirdviewbench.data.tune.constants import (
    ACCEPT_PROBABILITY,
    MAX_CONSECUTIVE_REJECTIONS,
    MAX_ROUNDS,
    SECTIONS,
    STRATA,
    Section,
    Stratum,
    View,
)
from thirdviewbench.data.tune.formulas import delta_floor_of, tune_formula
from thirdviewbench.data.tune.loop import (
    BUNDLE_FILE,
    bundle_dir,
    require_known_leaves,
    require_same_files,
    same_runs,
)
from thirdviewbench.data.tune.util import (
    GivenPath,
    close,
    now,
    parse_lines,
    parsed,
    pinned_path,
    read_lines,
    read_record,
    sha256_at,
    sha256_of,
)
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.unread import is_file_at


class Pinned(NamedTuple):
    """What the log holds an incumbent's verdict to: its Val runs by hash, its Val reading and the record it is pinned in, and the baseline's Val reading and Round 0's record."""

    val_runs: Mapping[View, Sequence[RunFile]]
    incumbent_val: ValScore
    incumbent_record: FileRecord
    baseline_val: ValScore
    baseline_record: FileRecord


class Standing(NamedTuple):
    """Where the find section stands after the rounds walked so far: its incumbent, the incumbent's Tune runs and the Tune_score it is held to, and what its next verdict is held to."""

    incumbent: CandidateFile
    tune_runs: Mapping[Stratum, Mapping[View, Sequence[RunFile]]]
    tune_score: float
    pinned: Pinned


def in_order(
    rounds: Sequence[RoundRecord], loop: Loop, where: Place
) -> list[RoundRecord]:
    """The rounds as the loop's log in order.

    Raises:
        ValueError: a line is of another loop or out of order, named by `where` and the line.
    """

    for number, record in enumerate(rounds, 1):
        if record.loop != loop.id:
            raise ValueError(f"{line_place(where, number)}: belongs to another loop")

        if record.round != number:
            raise ValueError(
                f"{line_place(where, number)}: round {record.round} where round {number} "
                "is next"
            )

    return list(rounds)


def read_rounds(given: GivenPath, loop: Loop) -> list[RoundRecord]:
    """Every round of the loop's log in order, an empty list for a log not there yet.

    Raises:
        ValueError: a line is outside the model, of another loop, or out of order, named by the log's place and the line.
    """

    return in_order(read_lines(RoundRecord, given), loop, given.where)


def gate_summary(verdict: GateVerdict, given: GivenPath) -> GateSummary:
    """The gate verdict given as the log carries it."""

    reading = verdict.reading

    return GateSummary(
        path=str(given.path),
        sha256=sha256_at(given),
        resamples=reading.bootstrap.resamples,
        seed=reading.bootstrap.seed,
        candidate_runs=verdict.candidate_runs,
        candidate_val_score=reading.candidate_val.score,
        incumbent_val_score=reading.incumbent_val.score,
        candidate_ap_comb=reading.candidate_val.val.ap_comb,
        delta=reading.delta,
        delta_floor=reading.delta_floor,
        probability_positive=reading.bootstrap.probability_positive,
        verdict=reading.verdict,
    )


def misplaced(record: FileRecord | CandidateFile) -> str | None:
    """What stands between a pinned file and its record, in fixed words: gone, the errno's kind, or moved bytes; None when it hashes as recorded."""

    path = pinned_path(record.path)
    try:
        if not is_file_at(path):
            return "is gone"

        found = sha256_of(path)
    except OSError as error:
        return why(error)

    return None if found == record.sha256 else "has moved"


def hashed(record: FileRecord, where: Place) -> GivenPath:
    """The file a record pins, there and hashing as recorded, placed by the role the caller names it by and never by the stored path.

    Raises:
        ValueError: the file is gone, cannot be read, or its bytes changed, by the place and the kind.
    """

    problem = misplaced(record)
    if problem is not None:
        raise ValueError(f"{where}: {problem}")

    return GivenPath(where, pinned_path(record.path))


def picked_entry_of(selection: Selection) -> TuneEntry:
    """The selection's entry of the candidate it picked."""

    return next(
        entry
        for entry in selection.candidates
        if entry.candidate.sha256 == selection.picked.sha256
    )


def incumbent_score_of(entry: TuneEntry) -> float:
    """The Tune_score a candidate is held to once it is the incumbent: its own strata and length excess under no KL penalty, which the incumbent never pays."""

    strata = entry.tune.strata
    on_random = strata["random"].ap_comb
    on_keyword = strata["keyword"].ap_comb
    if on_random is None or on_keyword is None:
        raise ValueError("the incumbent's Tune strata carry no AP_comb")

    return tune_formula(on_random, on_keyword, strata["random"].len_excess, 0.0)


def played_by(rounds: Sequence[RoundRecord], section: Section) -> list[SectionRound]:
    """The find section's open rounds, in order: the ones it played a candidate in."""

    return [
        record.sections[section]
        for record in rounds
        if record.sections[section].status == "open"
    ]


def consecutive_rejections(played: Sequence[SectionRound]) -> int:
    """How many of the find section's last rounds were rejected, back to its last acceptance."""

    count = 0
    for section_round in reversed(played):
        if section_round.outcome != "rejected":
            break

        count += 1

    return count


def status_of(
    rounds: Sequence[RoundRecord], section: Section, baseline: CandidateFile
) -> SectionStatus:
    """Where the loop stands: frozen once it played MAX_ROUNDS rounds or its last MAX_CONSECUTIVE_REJECTIONS were rejected, open before; with its incumbent, the baseline until a candidate is accepted."""

    played = played_by(rounds, section)
    rejections = consecutive_rejections(played)
    incumbent = played[-1].incumbent_after if played else baseline

    frozen = len(played) >= MAX_ROUNDS or rejections >= MAX_CONSECUTIVE_REJECTIONS

    return SectionStatus(
        section=section,
        status="frozen" if frozen else "open",
        rounds_played=len(played),
        consecutive_rejections=min(rejections, MAX_CONSECUTIVE_REJECTIONS),
        incumbent=incumbent,
    )


def status_words(status: SectionStatus) -> str:
    """Why the section stands where it does, in fixed words off its counts: the rounds played and the consecutive rejections."""

    if status.status == "frozen" and status.rounds_played >= MAX_ROUNDS:
        return f"{status.rounds_played} rounds played"

    if status.status == "frozen":
        return f"{status.consecutive_rejections} consecutive rejected rounds"

    return (
        f"{status.rounds_played} rounds played, {status.consecutive_rejections} "
        "consecutive rejected"
    )


def statuses_of(
    rounds: Sequence[RoundRecord], loop: Loop
) -> dict[Section, SectionStatus]:
    """The find section's status under the loop's baseline, keyed by the find section."""

    return {section: status_of(rounds, section, loop.baseline) for section in SECTIONS}


def accepted_in(
    rounds: Sequence[RoundRecord], section: Section, file: CandidateFile
) -> int:
    """The round the file was accepted in as the find section's candidate, 0 for a file never accepted, the baseline among them."""

    for record in reversed(rounds):
        played = record.sections[section]
        accepted = played.outcome == "accepted" and played.candidate is not None
        if accepted and played.candidate.sha256 == file.sha256:
            return record.round

    return 0


def require_consistent(verdict: GateVerdict, where: Place, round0: Round0) -> None:
    """Refuse a verdict whose Round-0 figures are not Round 0's: the section_run_spread, the floor it gives and the bar; the arithmetic within the reading the record refused on its own.

    Raises:
        ValueError: any of these, named by the file.
    """

    reading = verdict.reading
    section = verdict.section
    spread = round0.sections[section].spread
    problems = {
        f"the verdict's section_run_spread {reading.section_run_spread} is not Round 0's {spread}": (
            not close(reading.section_run_spread, spread)
        ),
        f"the verdict's floor {reading.delta_floor} is not Round 0's {delta_floor_of(spread)}": (
            not close(reading.delta_floor, delta_floor_of(spread))
        ),
        f"the verdict's bar {reading.accept_probability} is not {ACCEPT_PROBABILITY}": (
            not close(reading.accept_probability, ACCEPT_PROBABILITY)
        ),
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(f"{where}: {problem}")


def require_pinned_readings(verdict: GateVerdict, where: Place, pinned: Pinned) -> None:
    """Refuse a verdict whose incumbent Val runs are not the pinned ones, that pins the incumbent's or the baseline's reading in another record than the log's, or whose incumbent or baseline reading is not that record's, figure for figure.

    Raises:
        ValueError: any of these, named by the file.
    """

    reading = verdict.reading
    problems = {
        TuneReason.VAL_RUNS_NOT_PINNED: (
            not same_runs(verdict.incumbent_runs, pinned.val_runs)
        ),
        TuneReason.INCUMBENT_PINNED_ELSEWHERE: (
            verdict.incumbent_pinned != pinned.incumbent_record
        ),
        TuneReason.BASELINE_PINNED_ELSEWHERE: (
            verdict.baseline_pinned != pinned.baseline_record
        ),
        TuneReason.INCUMBENT_READING_NOT_PINNED: (
            reading.incumbent_val != pinned.incumbent_val
        ),
        TuneReason.BASELINE_READING_NOT_ROUND0: (
            reading.baseline_val != pinned.baseline_val
        ),
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(f"{where}: {problem}")


def walked(
    played: SectionRound,
    where: Place,
    standing: Standing,
    loop: Loop,
    round0: Round0,
    record: RoundRecord,
) -> Standing:
    """The find section's standing after one open round, the round's records re-read and matched.

    Raises:
        ValueError: the selection or the gate is gone, moved, or not what the log says of it.
    """

    selection_record = played.selection
    candidate = played.candidate
    candidate_tune_score = played.candidate_tune_score
    incumbent_tune_score = played.incumbent_tune_score
    incumbent_after_tune_score = played.incumbent_after_tune_score
    if (
        selection_record is None
        or candidate is None
        or candidate_tune_score is None
        or incumbent_tune_score is None
        or incumbent_after_tune_score is None
    ):
        raise ValueError(
            f"{where}: an open round carries its selection, its candidate and its scores"
        )

    selection_file = hashed(selection_record, field_place(where, "selection"))
    selection = read_record(Selection, selection_file)
    require_known_leaves(selection, loop.vocabulary, selection_file.where)
    entry = picked_entry_of(selection)
    problems = {
        "the selection belongs to another loop": selection.loop != loop.id,
        f"the selection is round {selection.round}'s, not this round's": (
            selection.round != record.round
        ),
        f"the selection is of {selection.section}": selection.section
        != where.split()[-1],
        "the logged candidate is not the selection's pick": (
            candidate.sha256 != selection.picked.sha256
        ),
        "the logged Tune runs are not the selection's": (
            played.candidate_tune_runs != entry.runs
        ),
        "the logged shadow runs are not the selection's": (
            played.candidate_shadow_runs != entry.shadow_runs
        ),
        "the logged Tune scores are not the selection's": (
            not close(candidate_tune_score, entry.tune.score)
            or not close(incumbent_tune_score, selection.incumbent.tune.score)
        ),
        "the selection's incumbent is not the log's": (
            selection.incumbent.candidate.sha256 != standing.incumbent.sha256
        ),
        "the selection's incumbent Tune runs are not the pinned ones": any(
            not same_runs(
                selection.incumbent.runs.get(stratum, {}), standing.tune_runs[stratum]
            )
            for stratum in STRATA
        ),
        f"the selection's incumbent Tune_score {selection.incumbent.tune.score} is not the pinned {standing.tune_score}": (
            not close(selection.incumbent.tune.score, standing.tune_score)
        ),
        "the logged advance is not the selection's": played.advanced
        != selection.advances,
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(f"{where}: {problem}")

    pinned = standing.pinned
    if played.gate is not None:
        gate_record = FileRecord(path=played.gate.path, sha256=played.gate.sha256)
        gate_file = hashed(gate_record, field_place(where, "gate"))
        verdict = read_record(GateVerdict, gate_file)
        require_known_leaves(verdict, loop.vocabulary, gate_file.where)
        if gate_summary(verdict, gate_file) != played.gate:
            raise ValueError(
                f"{where}: the logged gate summary is not what the gate record gives"
            )

        if verdict.selection != played.selection:
            raise ValueError(
                f"{where}: the gate was admitted by another selection than the logged one"
            )

        if verdict.candidate.sha256 != candidate.sha256:
            raise ValueError(f"{where}: the gate record gates another candidate")

        require_consistent(verdict, gate_file.where, round0)
        require_pinned_readings(verdict, gate_file.where, pinned)
        if verdict.reading.verdict == "accepted":
            pinned = Pinned(
                val_runs=verdict.candidate_runs,
                incumbent_val=verdict.reading.candidate_val,
                incumbent_record=gate_record,
                baseline_val=pinned.baseline_val,
                baseline_record=pinned.baseline_record,
            )

    accepted = played.outcome == "accepted"
    after = candidate if accepted else standing.incumbent
    if played.incumbent_after.sha256 != after.sha256:
        raise ValueError(f"{where}: the incumbent after is not what the outcome gives")

    score_after = incumbent_score_of(entry) if accepted else standing.tune_score
    if not close(incumbent_after_tune_score, score_after):
        raise ValueError(
            f"{where}: the incumbent's pinned Tune_score {incumbent_after_tune_score} is "
            f"not what the round gives ({score_after})"
        )

    return Standing(
        incumbent=after,
        tune_runs=entry.runs if accepted else standing.tune_runs,
        tune_score=score_after,
        pinned=pinned,
    )


def standings_of(
    rounds: Sequence[RoundRecord], loop: Loop, round0: Round0
) -> dict[Section, Standing]:
    """Where the loop stands after the log, by the walk that verifies it, keyed by the find section.

    Each open round's selection and gate are re-read by hash, its candidate, runs, scores, advance,
    summary and outcome matched to them, its verdict's readings matched to the records pinned so
    far, and its incumbent after with the Tune_score it is held to carried forward from Round 0's.

    Raises:
        ValueError: a record is gone, moved or not what the log says of it, named by round.
    """

    standings = {
        section: Standing(
            incumbent=loop.baseline,
            tune_runs={stratum: dict(loop.runs[stratum]) for stratum in STRATA},
            tune_score=round0.tune[section].score,
            pinned=Pinned(
                val_runs=dict(loop.runs["val"]),
                incumbent_val=round0.val[section],
                incumbent_record=loop.round0,
                baseline_val=round0.val[section],
                baseline_record=loop.round0,
            ),
        )
        for section in SECTIONS
    }
    for record in rounds:
        for section, played in record.sections.items():
            where = round_place(record.round, section)
            standing = standings[section]
            if played.status == "frozen":
                if played.incumbent_after.sha256 != standing.incumbent.sha256:
                    raise ValueError(f"{where}: a frozen section keeps its incumbent")

                continue

            standings[section] = walked(played, where, standing, loop, round0, record)

    return standings


def require_log(rounds: Sequence[RoundRecord], loop: Loop, round0: Round0) -> None:
    """Refuse a log that is not what its hashed records give: the walk from Round 0 over every round.

    Raises:
        ValueError: a record is gone, moved or not what the log says of it, named by round.
    """

    standings_of(rounds, loop, round0)


def pinned_tune_runs(
    rounds: Sequence[RoundRecord], loop: Loop, round0: Round0, status: SectionStatus
) -> dict[Stratum, dict[View, list[RunFile]]]:
    """The incumbent's Tune runs as pinned: the loop's Round-0 runs for the baseline, the accepting round's for an accepted candidate."""

    runs = standings_of(rounds, loop, round0)[status.section].tune_runs

    return {
        stratum: {view: list(files) for view, files in runs[stratum].items()}
        for stratum in STRATA
    }


def pinned_val_runs(
    rounds: Sequence[RoundRecord], loop: Loop, round0: Round0, status: SectionStatus
) -> dict[View, list[RunFile]]:
    """The incumbent's Val runs as pinned: the loop's Round-0 runs for the baseline, the accepting verdict's for an accepted candidate."""

    runs = standings_of(rounds, loop, round0)[status.section].pinned.val_runs

    return {view: list(files) for view, files in runs.items()}


def pinned_tune_score(
    rounds: Sequence[RoundRecord], round0: Round0, loop: Loop, status: SectionStatus
) -> float:
    """The Tune_score the incumbent is held to: Round 0's for the baseline, an accepted candidate's own less its KL term, as the log carried it forward."""

    return standings_of(rounds, loop, round0)[status.section].tune_score


def pinned_of(
    rounds: Sequence[RoundRecord], round0: Round0, loop: Loop, status: SectionStatus
) -> Pinned:
    """What the find section's next verdict is held to: the incumbent's Val runs and reading with the record they are pinned in, and the baseline's with Round 0's."""

    return standings_of(rounds, loop, round0)[status.section].pinned


def require_validation_record(
    record: FileRecord,
    loop: Loop,
    number: int,
    section: Section,
    candidate: CandidateFile,
    incumbent: CandidateFile,
    where: Place,
) -> Validation:
    """The validation a record pins, which admits the candidate, placed by `where`.

    There and as hashed, of this loop, round and the find section, of this candidate against this
    incumbent, read against the round's canonical bundle and error table, both still as hashed
    and the table the one the bundle lists, and passing.

    Raises:
        ValueError: any of these fails, named by the place.
    """

    given = hashed(record, where)
    validation = read_record(Validation, given)
    folder = bundle_dir(loop, number)
    problems = {
        "belongs to another loop": validation.loop != loop.id,
        f"is of round {validation.round}, not {number}": validation.round != number,
        f"is of {validation.section}, not {section}": validation.section != section,
        "validates another candidate": (
            validation.candidate.sha256 != candidate.sha256
        ),
        "validates against another baseline than the incumbent": (
            validation.baseline.sha256 != incumbent.sha256
        ),
        f"read another bundle than round {number}'s": (
            validation.bundle.path != str(folder / BUNDLE_FILE)
            or validation.error_table.path != str(folder / ERROR_TABLE_FILE)
        ),
        "found the candidate invalid": not validation.valid,
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(f"{where}: the validation {problem}")

    require_same_files(
        [validation.bundle, validation.error_table],
        "the validation's bundle file",
        where,
    )
    bundle = read_record(
        Bundle, GivenPath(field_place(where, "bundle"), Path(validation.bundle.path))
    )
    listed = next(
        (file for file in bundle.files if file.path == ERROR_TABLE_FILE), None
    )
    if listed is None or listed.sha256 != validation.error_table.sha256:
        raise ValueError(
            f"{where}: the validation's error table is not the one its bundle lists"
        )

    return validation


def require_tune_chars(
    entry: TuneEntry, loop: Loop, section: Section, where: Place
) -> None:
    """Refuse a Tune entry anchored to other Round-0 characters than the loop's; the rest of its arithmetic the record refused on its own.

    Raises:
        ValueError: a stratum's chars_round0 is not the loop's, named by the entry's place.
    """

    for stratum in STRATA:
        if entry.tune.strata[stratum].chars_round0 != loop.chars[section]:
            raise ValueError(
                f"{where}: a Tune_{stratum} length excess is anchored to "
                f"{entry.tune.strata[stratum].chars_round0} characters, not Round 0's "
                f"{loop.chars[section]}"
            )


def best_of(selection: Selection) -> tuple[CandidateFile, bool]:
    """What the selection carries, as its own scores gave it: the picked candidate and whether it advances."""

    return selection.picked, selection.advances


def require_selection(
    selection: Selection,
    given: GivenPath,
    loop: Loop,
    number: int,
    status: SectionStatus,
    standing: Standing,
) -> None:
    """Refuse a selection that does not fit the loop, the round or the log.

    Another loop or round, a section other than find, another incumbent than the log's or other Tune runs than the
    pinned ones, an incumbent Tune score other than the pinned one, other characters than the
    loop's, or a candidate unvalidated or whose validation does not admit it for find and the
    round; its pick, advance and arithmetic the record refused on its own.

    Raises:
        ValueError: any of these, named by the selection's place, an entry by its number there.
    """

    section = status.section
    problems = {
        "the selection belongs to another loop": selection.loop != loop.id,
        f"the selection was made for round {selection.round}, not round {number}": (
            selection.round != number
        ),
        f"the selection is of {selection.section}, not {section}": (
            selection.section != section
        ),
        "the selection's incumbent is not the log's": (
            selection.incumbent.candidate.sha256 != status.incumbent.sha256
        ),
        "the selection's incumbent Tune runs are not the pinned ones": any(
            not same_runs(
                selection.incumbent.runs.get(stratum, {}), standing.tune_runs[stratum]
            )
            for stratum in STRATA
        ),
        f"the selection's incumbent Tune_score {selection.incumbent.tune.score} is not the pinned {standing.tune_score}": (
            not close(selection.incumbent.tune.score, standing.tune_score)
        ),
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(f"{given.where}: {problem}")

    require_tune_chars(
        selection.incumbent, loop, section, field_place(given.where, "incumbent")
    )
    for number_in, entry in enumerate(selection.candidates, start=1):
        place = named_place(given.where, "candidate", number_in)
        require_tune_chars(entry, loop, section, place)
        if not entry.validated or entry.validation is None:
            raise ValueError(f"{place}: entered the selection unvalidated")

        require_validation_record(
            entry.validation,
            loop,
            number,
            section,
            entry.candidate,
            status.incumbent,
            field_place(place, "validation"),
        )


def require_verdict(
    verdict: GateVerdict,
    given: GivenPath,
    loop: Loop,
    round0: Round0,
    number: int,
    status: SectionStatus,
    selection: tuple[Selection, GivenPath],
    pinned: Pinned,
) -> None:
    """Refuse a verdict that does not fit the loop, the round, the selection, the log or Round 0.

    Another loop or round, a section other than find; a candidate other than the selection's pick; an incumbent or
    baseline other than the log's and the loop's; a selection file other than the one given; a
    bootstrap other than the loop's; incumbent runs or readings other than the pinned records';
    Round-0 figures other than Round 0's; a validation other than the selection's for this
    candidate.

    Raises:
        ValueError: any of these, named by the verdict's place.
    """

    section = status.section
    reading = verdict.reading
    picked_selection, selection_file = selection
    problems = {
        "the verdict belongs to another loop": verdict.loop != loop.id,
        f"the verdict is of round {verdict.round}, not {number}": verdict.round
        != number,
        f"the verdict is of {verdict.section}, not {section}": verdict.section
        != section,
        "the verdict gates another candidate than the selection's pick": (
            verdict.candidate.sha256 != picked_selection.picked.sha256
        ),
        "the verdict's incumbent is not the log's": (
            verdict.incumbent.sha256 != status.incumbent.sha256
        ),
        "the verdict's baseline is not the loop's": (
            verdict.baseline.sha256 != loop.baseline.sha256
        ),
        "the verdict was admitted by another selection than the round's": (
            verdict.selection.sha256 != sha256_at(selection_file)
        ),
        f"the verdict ran {reading.bootstrap.resamples} resamples, not the loop's {loop.resamples}": (
            reading.bootstrap.resamples != loop.resamples
        ),
        f"the verdict ran under the seed {reading.bootstrap.seed}, not the loop's {loop.seed}": (
            reading.bootstrap.seed != loop.seed
        ),
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(f"{given.where}: {problem}")

    require_pinned_readings(verdict, given.where, pinned)
    require_consistent(verdict, given.where, round0)
    picked_entry = picked_entry_of(picked_selection)
    if (
        picked_entry.validation is None
        or verdict.validation.sha256 != picked_entry.validation.sha256
    ):
        raise ValueError(
            f"{given.where}: the verdict's validation is not the one the selection "
            "admitted the pick by"
        )

    require_validation_record(
        verdict.validation,
        loop,
        number,
        section,
        verdict.candidate,
        status.incumbent,
        field_place(given.where, "validation"),
    )


def open_round(
    status: SectionStatus,
    standing: Standing,
    selection: tuple[Selection, GivenPath],
    verdict: tuple[GateVerdict, GivenPath] | None,
    loop: Loop,
    round0: Round0,
    number: int,
) -> SectionRound:
    """An open find section's round from its Tune selection and, when the pick advanced, its gate verdict, each read back through its model and checked against the loop, the round, Round 0 and the log.

    Raises:
        ValueError: the selection or the verdict does not fit, or a verdict comes without an advance or an advance without one.
    """

    given, selection_file = selection
    picked_selection = parsed(Selection, given.model_dump_json(), selection_file.where)
    require_selection(picked_selection, selection_file, loop, number, status, standing)
    if picked_selection.advances != (verdict is not None):
        raise ValueError(
            f"{status.section}: a pick that advanced has a gate verdict, one that did not has none"
        )

    picked_entry = picked_entry_of(picked_selection)
    gate = None
    outcome = "rejected"
    incumbent_after = status.incumbent
    score_after = standing.tune_score
    if verdict is not None:
        given_verdict, verdict_file = verdict
        record = parsed(
            GateVerdict, given_verdict.model_dump_json(), verdict_file.where
        )
        require_verdict(
            record,
            verdict_file,
            loop,
            round0,
            number,
            status,
            (picked_selection, selection_file),
            standing.pinned,
        )
        gate = gate_summary(record, verdict_file)
        if record.reading.verdict == "accepted":
            outcome = "accepted"
            incumbent_after = picked_selection.picked
            score_after = incumbent_score_of(picked_entry)

    return SectionRound(
        status="open",
        selection=FileRecord(
            path=str(selection_file.path), sha256=sha256_at(selection_file)
        ),
        candidate=picked_selection.picked,
        candidate_tune_runs=picked_entry.runs,
        candidate_shadow_runs=picked_entry.shadow_runs,
        candidate_tune_score=picked_entry.tune.score,
        incumbent_tune_score=picked_selection.incumbent.tune.score,
        advanced=picked_selection.advances,
        gate=gate,
        outcome=outcome,
        incumbent_after=incumbent_after,
        incumbent_after_tune_score=score_after,
    )


def frozen_round(status: SectionStatus) -> SectionRound:
    """A frozen find section's round: nothing played, the incumbent carried."""

    return SectionRound(
        status="frozen",
        selection=None,
        candidate=None,
        candidate_tune_runs=None,
        candidate_shadow_runs=None,
        candidate_tune_score=None,
        incumbent_tune_score=None,
        advanced=False,
        gate=None,
        outcome="frozen",
        incumbent_after=status.incumbent,
        incumbent_after_tune_score=None,
    )


def round_of(
    rounds: Sequence[RoundRecord],
    loop: Loop,
    round0: Round0,
    selections: Mapping[Section, tuple[Selection, GivenPath]],
    verdicts: Mapping[Section, tuple[GateVerdict, GivenPath]],
) -> RoundRecord:
    """The next round's record: the find section's round from its selection and verdict when open, carried when frozen, the log so far walked first.

    Raises:
        ValueError: the find section is frozen, a frozen find section was given a selection, an open one none, or the find section's inputs do not fit the loop, the round or the log.
    """

    statuses = statuses_of(rounds, loop)
    if all(status.status == "frozen" for status in statuses.values()):
        raise ValueError("the section is frozen: the loop is over, the lock is next")

    standings = standings_of(rounds, loop, round0)
    number = len(rounds) + 1
    sections = {}
    for section, status in statuses.items():
        if status.status == "frozen":
            if section in selections:
                raise ValueError(
                    f"{section} is frozen ({status_words(status)}) and plays no round"
                )

            sections[section] = frozen_round(status)
            continue

        if section not in selections:
            raise ValueError(f"{section} is open and needs its Tune selection")

        sections[section] = open_round(
            status,
            standings[section],
            selections[section],
            verdicts.get(section),
            loop,
            round0,
            number,
        )

    return RoundRecord(loop=loop.id, round=number, written_at=now(), sections=sections)


def append_round(given: GivenPath, record: RoundRecord, loop: Loop) -> None:
    """Add the record as the loop's log's next line, the file held under an exclusive lock from the check of what is there to the write, so two appends never both land as one round.

    Raises:
        ValueError: the record's round is not the next, or the log is another loop's.
    """

    try:
        given.path.parent.mkdir(parents=True, exist_ok=True)
        with given.path.open("a+b") as file:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
            file.seek(0)
            rounds = in_order(
                parse_lines(RoundRecord, file.read(), given.where), loop, given.where
            )
            if record.round != len(rounds) + 1:
                raise ValueError(
                    f"{given.where}: round {record.round} where round "
                    f"{len(rounds) + 1} is next"
                )

            file.write((record.model_dump_json() + "\n").encode("utf-8"))
            file.flush()
    except OSError as error:
        refuse(ValueError(f"{given.where}: {why(error)}"))


def moved_files(rounds: Sequence[RoundRecord]) -> list[str]:
    """Every picked candidate file whose bytes no longer hash as the log recorded, each named by its round and the role, never by the stored path."""

    moved = []
    for record in rounds:
        for section, section_round in record.sections.items():
            candidate = section_round.candidate
            if candidate is None:
                continue

            problem = misplaced(candidate)
            if problem is not None:
                moved.append(
                    f"{round_place(record.round, section)}: picked candidate: {problem}"
                )

    return moved


def require_unmoved(rounds: Sequence[RoundRecord]) -> None:
    """Refuse a log whose picked candidate files moved.

    Raises:
        ValueError: a picked file is gone or changed, each named.
    """

    moved = moved_files(rounds)
    if moved:
        raise ValueError(
            f"{len(moved)} picked candidate file(s) moved since the log recorded them: "
            + "; ".join(moved)
        )

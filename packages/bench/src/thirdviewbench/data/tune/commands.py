"""The tune loop's commands, one function per subcommand, each under one loop record that it reads and verifies before it touches an input, each record written once at the place the loop gives it.

locks makes the Tune-only locks; round0 freezes the loop: the splits, the pins, the locked seed
and resamples, the noise, the baseline's scores; shadow chooses the shadow model the locks left
open; selftest runs the gate's three controls; select scores candidates on Tune and selects, once
per round; validate checks a proposer's output for a round; gate runs the Val gate on the round's
admitted candidate, once; rounds_append, rounds_status and rounds_verify append to, show and
verify the log; tradeoff reads the winner's recall and precision grid; lock
writes the lock; replay scores the sealed set once; brief writes the round's one bundle; curve
prints the table. No command makes a model call.

A path given to a command becomes, at the boundary, the one value every reader takes: its place
the argument's own text and its path resolved, so no record depends on the current folder and no
line names a resolved path, a stored one, or a file by any name but the one the argument gave or
its role in a record. A refusal is one ValueError of one line, the command's name and the reason,
the reason naming the place and the kind.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from pathlib import Path

from thirdviewbench.contracts.refusal import Given, RefusalError, file_place, refuse
from thirdviewbench.contracts.tune.brief import Tags, Validation
from thirdviewbench.contracts.tune.gate import GateVerdict, Selection, TuneEntry
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, Vocabulary
from thirdviewbench.contracts.tune.locks import Lock, Shadow, TradeOff
from thirdviewbench.contracts.tune.loop import Loop, Round0, SplitRecord
from thirdviewbench.contracts.tune.replay import Replay, SealedRuns
from thirdviewbench.contracts.tune.words import (
    ERROR_TABLE_FILE,
    SCORED_SPLITS,
    ScoredSplit,
)
from thirdviewbench.data.audit.questions import names_of, question_source
from thirdviewbench.data.tune.access import (
    Loaded,
    file_of,
    load_runs,
    read_question_set,
    read_split,
    run_paths,
    vocabulary_of,
)
from thirdviewbench.data.tune.constants import (
    FIND,
    REPORT_THRESHOLD,
    RESAMPLES,
    SECTIONS,
    SEED,
    STRATA,
    TEMPLATES,
    VIEWS_OF,
    Section,
    Stratum,
    View,
)
from thirdviewbench.data.tune.frame import (
    Frame,
    admitted_selection,
    asked_under,
    baseline_tune_readings,
    baseline_val_readings,
    candidate_of,
    exact_readings,
    incumbent_val,
    locks_under,
    pair_of,
    passing_validation,
    require_asked_alike,
    require_asked_under,
    require_bundle,
    require_incumbent,
    require_pinned_tune,
    require_selftest,
    shadow_files,
    split_record,
    tune_entry,
    tune_loads,
    val_of,
)
from thirdviewbench.data.tune.gate import gate_of, selection_of, selection_words
from thirdviewbench.data.tune.gate import text_of as gate_text
from thirdviewbench.data.tune.locks import TuneRuns, chosen_words, locks_of, shadow_lock
from thirdviewbench.data.tune.locks import text_of as locks_text
from thirdviewbench.data.tune.loop import (
    BUNDLE_DIR,
    BUNDLE_FILE,
    LOCK_FILE,
    LOCKS_FILE,
    LOOP_FILE,
    REPLAY_FILE,
    ROUND0_FILE,
    ROUNDS_FILE,
    SHADOW_FILE,
    bundle_dir,
    gate_path,
    next_validation_path,
    pins_of,
    require_disjoint,
    require_distinct,
    require_fresh,
    require_known_leaves,
    require_same_runs,
    same_loop,
    sealed_identity,
    selection_path,
    selftest_path,
    sessions_of,
    sessions_sha256,
    tradeoff_path,
    validation_attempts,
    with_identity,
)
from thirdviewbench.data.tune.prepare.selftest import selftest_of
from thirdviewbench.data.tune.prepare.selftest import text_of as selftest_text
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.report.curve import points_of, table_of
from thirdviewbench.data.tune.report.lock import lock_of, threshold_of, trade_off_of
from thirdviewbench.data.tune.report.replay import (
    played_picks,
    replay_of,
    require_lock,
    require_picks,
    sealed_reasons,
    sealed_verdict,
)
from thirdviewbench.data.tune.round.brief import (
    SectionBrief,
    error_table,
    history_of,
    write_bundle,
)
from thirdviewbench.data.tune.round.validate import (
    problem_words,
    require_frozen_overall,
    validation_of,
)
from thirdviewbench.data.tune.rounds import (
    Pinned,
    append_round,
    moved_files,
    pinned_of,
    round_of,
    status_words,
)
from thirdviewbench.data.tune.score import measured_leaves_of, section_ap_under
from thirdviewbench.data.tune.shapes import Split
from thirdviewbench.data.tune.spreads import baseline_reading, noise_of
from thirdviewbench.data.tune.util import (
    GivenPath,
    canonical,
    cell,
    close,
    complete,
    existing_file,
    given_path,
    is_file_at,
    key_values,
    listed,
    now,
    probability_of_text,
    read_identified,
    read_input,
    read_record,
    record_file,
    require_absent,
    require_record_shape,
    require_tune_side,
    sha256_at,
    under,
    write_record_once,
)
from thirdviewbench.readers.refused import by_contract, one_line, why

# The self-test's lift of every positive's overall over the highest negative's when no amount is given.
DEFAULT_AMOUNT = 0.3


def named[**Flags](
    command: str,
) -> Callable[[Callable[Flags, None]], Callable[Flags, None]]:
    """The command's function with its refusal under the command's name: one line, the name, then the reason, as the loop's command line printed one.

    The command's boundary: a contract's refusal is re-said by its contract, the model's name
    before its problems; any other ValueError is the command's own refusal; an OS error no reader
    placed is refused by the place the boundary knows, the command's typed argument whose file
    the error names, as typed, or none, and the errno's kind, so no raw OS error leaves a command
    whatever a site inside forgot.
    """

    def under(run: Callable[Flags, None]) -> Callable[Flags, None]:
        @wraps(run)
        def refusing(*args: Flags.args, **kwargs: Flags.kwargs) -> None:
            try:
                run(*args, **kwargs)
            except RefusalError as error:
                refuse(ValueError(f"{command}: {by_contract(error)}"))
            except ValueError as error:
                refuse(ValueError(f"{command}: {one_line(error)}"))
            except OSError as error:
                refuse(
                    ValueError(
                        f"{command}: {unplaced_kind(error, [*args, *kwargs.values()])}"
                    )
                )

        return refusing

    return under


def unplaced_kind(error: OSError, arguments: Sequence[object]) -> str:
    """An OS error no reader placed, in the words a line may carry: the errno's kind, under the typed spelling of the command's Path argument whose resolved file the error names, when one does; never the error's own path or words."""

    named = error.filename
    kind = why(error)
    if named is None:
        return kind

    for value in arguments:
        if isinstance(value, Path):
            given = given_path(value)
            if given.path == Path(str(named)).resolve():
                return f"{given.where}: {kind}"

    return kind


def stratum_paths(texts: Sequence[str], what: str) -> dict[Stratum, GivenPath]:
    """Per Tune stratum, the Runs record named as random=PATH keyword=PATH, both given, each a record file by path and shape, as given.

    Raises:
        ValueError: a stratum is missing or named twice, or a path is no record file.
    """

    return {
        stratum: record_file(Path(text))
        for stratum, text in complete(
            key_values(texts, STRATA, what), STRATA, what
        ).items()
    }


def units_files[K: str](runs: Mapping[K, GivenPath]) -> dict[K, GivenPath]:
    """Per Runs record given, the units file it names, placed under the record, each there.

    Raises:
        ValueError: a record names a units file that is not there, by the record's place and the field.
    """

    units = {name: run_paths(given).units for name, given in runs.items()}
    for file in units.values():
        if not is_file_at(file):
            raise ValueError(f"{file.where}: names a units file that is not there")

    return units


def named_values(texts: Sequence[str]) -> list[tuple[str, str]]:
    """Every NAME=VALUE argument split at its first equals sign.

    Raises:
        ValueError: an argument has no equals sign.
    """

    pairs = []
    for text in texts:
        name, equals, value = text.partition("=")
        if equals == "" or name == "":
            raise ValueError(f"{text}: not NAME=VALUE")

        pairs.append((name, value))

    return pairs


def shadow_pairs(
    given: Sequence[Sequence[str]],
    strata: Mapping[Stratum, SplitRecord],
    baseline: CandidateFile,
    vocabulary: Vocabulary,
) -> list[tuple[Given, TuneRuns]]:
    """Every shadow model's NAME random=RUNS keyword=RUNS as a named run pair, read as the locks read one."""

    return [
        (
            Given(name),
            pair_of(
                stratum_paths(pairs, f"--shadow {name}"),
                strata,
                baseline,
                f"--shadow {name}",
                vocabulary,
            ),
        )
        for name, *pairs in given
    ]


def round0_lines(loop: Loop, record: Round0) -> list[str]:
    """What round0 prints: the loop by id, root and locked numbers, the find call's AP_overall per run with the runs it reads and its spread, and the find section's spread, how many of the vocabulary's leaves Val measures, and the scores."""

    measured = loop.splits["val"].measured_leaves
    lines = [f"loop {loop.id[:12]}: seed {loop.seed}, {loop.resamples} resamples"]
    for view, noise in record.views.items():
        figures = " ".join(cell(figure) for figure in noise.ap_overall_per_run)
        lines.append(
            f"{view}: AP_overall per run {figures}, reads {noise.reading_runs} run(s), "
            f"view_run_spread {cell(noise.spread)}"
        )
    lines.extend(
        f"{section}: section_run_spread {cell(record.sections[section].spread)}, measured Val "
        f"leaves {len(measured[section])} of {len(loop.vocabulary.leaves)}, "
        f"Tune_score {cell(record.tune[section].score)}, Val_score "
        f"{cell(record.val[section].score)}"
        for section in SECTIONS
    )

    return lines


@named("locks")
def locks(
    root: Path,
    baseline: Path,
    tune: Sequence[str],
    shadow: Sequence[Sequence[str]] = (),
    shadow_refused: Sequence[str] = (),
) -> None:
    """Make the Tune-only locks once under a fresh root, before Round 0.

    The shadow model among the models given, every run Tune-side under the baseline's file and
    the vocabulary its find section declares, the two units files distinct and disjoint before a
    label is parsed; the record names the vocabulary and the Tune runs Round 0 takes, the
    baseline's own.

    Args:
        root: the artifacts root, fresh.
        baseline: the baseline question set file, which fixes the vocabulary.
        tune: random=RUNS keyword=RUNS, the baseline's Tune Runs records.
        shadow: per shadow model, its name then random=RUNS keyword=RUNS, the first named winning a tie.
        shadow_refused: NAME=FILE per shadow model the route refused, with the runner's refusal file, given with no shadow pair; the shadow command chooses the model later.
    """

    given = given_path(root)
    root = given.path
    baseline_given = existing_file(baseline)
    require_tune_side(given)
    out = canonical(LOCKS_FILE, root / LOCKS_FILE)
    require_absent(out, "the locks record")
    require_fresh(root)
    baseline_set = read_question_set(baseline_given)
    baseline_file = file_of("baseline", baseline_set, baseline_given.path)
    vocabulary = vocabulary_of(baseline_set)
    own_paths = stratum_paths(tune, "--tune")
    units_paths = units_files(own_paths)
    require_distinct(units_paths)
    require_disjoint(
        {stratum: sessions_of(units) for stratum, units in units_paths.items()}
    )
    strata = {
        stratum: split_record(
            stratum, read_split(units, vocabulary), units, vocabulary.leaves
        )
        for stratum, units in units_paths.items()
    }

    own = pair_of(own_paths, strata, baseline_file, "--tune", vocabulary)
    shadows = shadow_pairs(shadow, strata, baseline_file, vocabulary)
    refusals = {}
    for name, text in named_values(shadow_refused):
        if name in refusals:
            raise ValueError(f"--shadow-refused {name}: named twice")

        refusals[name] = given_path(Path(text))

    record = locks_of(
        strata, own, shadows, refusals, baseline_file, vocabulary, str(root), now()
    )
    write_record_once(out, record, "the locks record")
    print(locks_text(record), end="")


@named("round0")
def round0(
    root: Path, baseline: Path, val: Path, sealed_units: Path, template: Sequence[str]
) -> None:
    """Freeze the loop under the locks.

    The root on the Tune side, the vocabulary the baseline set declares, the one the locks were
    made under, the Tune runs the locks named and the Val runs, the four units files distinct by
    bytes and disjoint by session before a label of any is parsed, the sealed set read for its
    sessions alone, the pins, the locked seed and resamples, the noise, the reading runs, the
    Round-0 run files by hash, and the baseline's Tune and Val scores.

    Args:
        root: the artifacts root, holding the locks and nothing else yet.
        baseline: the baseline question set file, which fixes the vocabulary.
        val: the baseline's Runs record on Val.
        sealed_units: the sealed units file, read for its sha256 and sessions alone.
        template: proposer=FILE, trimmer=FILE and merger=FILE, pinned for the loop.
    """

    given = given_path(root)
    root = given.path
    baseline_given = existing_file(baseline)
    val_given = record_file(val)
    sealed_given = existing_file(sealed_units)
    require_tune_side(given)
    require_fresh(root)
    created_at = now()
    baseline_set = read_question_set(baseline_given)
    baseline_file = file_of("baseline", baseline_set, baseline_given.path)
    vocabulary = vocabulary_of(baseline_set)
    locked = locks_under(root, baseline_file, vocabulary)
    locks_file = canonical(LOCKS_FILE, root / LOCKS_FILE)
    tune_records = {
        stratum: under(locks_file, f"tune.{stratum}", Path(locked.tune[stratum].path))
        for stratum in STRATA
    }
    for given in tune_records.values():
        require_tune_side(given, *run_paths(given).every_file())
    pins = pins_of(
        {
            name: given_path(Path(text))
            for name, text in complete(
                key_values(template, TEMPLATES, "--template"), TEMPLATES, "--template"
            ).items()
        },
        created_at,
    )

    runs_paths: dict[ScoredSplit, GivenPath] = {**tune_records, "val": val_given}
    units_paths = units_files(runs_paths)
    require_distinct({**units_paths, "sealed": sealed_given})
    sessions = {name: sessions_of(units) for name, units in units_paths.items()}
    sealed = sessions_of(sealed_given)
    require_disjoint({**sessions, "sealed": sealed})
    splits: dict[ScoredSplit, Split] = {
        name: read_split(units, vocabulary) for name, units in units_paths.items()
    }
    frozen = {
        name: split_record(name, split, units_paths[name], vocabulary.leaves)
        for name, split in splits.items()
    }

    loads = {
        name: load_runs(given, frozen[name].units_sha256, baseline_file, vocabulary)
        for name, given in runs_paths.items()
    }
    require_asked_alike(loads)

    on_val = loads["val"]
    measured = frozen["val"].measured_leaves
    views, sections = noise_of(on_val.readings, measured)
    reading_runs = {view: noise.reading_runs for view, noise in views.items()}
    loop = Loop(
        id="0" * 64,
        created_at=created_at,
        root=str(root),
        seed=SEED,
        resamples=RESAMPLES,
        baseline=baseline_file,
        vocabulary=vocabulary,
        pins=pins,
        splits=frozen,
        sealed=sealed_identity(sealed_given, sealed),
        reading_runs=reading_runs,
        chars=on_val.chars,
        runs={name: loads[name].files for name in SCORED_SPLITS},
        round0=FileRecord(path=str(root / ROUND0_FILE), sha256="0" * 64),
        locks=FileRecord(path=str(locks_file.path), sha256=sha256_at(locks_file)),
        rounds_path=str(root / ROUNDS_FILE),
        lock_path=str(root / LOCK_FILE),
        replay_path=str(root / REPLAY_FILE),
    )

    tune_scores = {}
    val_scores = {}
    for section in SECTIONS:
        held = {
            view: baseline_reading(
                on_val.readings[view], view, reading_runs[view], on_val.where
            )
            for view in VIEWS_OF[section]
        }
        val_scores[section] = val_of(section, loop, on_val, held)
        tune_held = {
            stratum: baseline_tune_readings(loads[stratum], loop, section)
            for stratum in STRATA
        }
        tune_scores[section] = tune_entry(
            section,
            loop,
            baseline_file,
            {stratum: loads[stratum] for stratum in STRATA},
            tune_held,
            None,
            None,
            None,
        ).tune

    record = Round0(
        written_at=created_at,
        views=views,
        sections=sections,
        tune=tune_scores,
        val=val_scores,
    )
    round0_file = canonical(ROUND0_FILE, root / ROUND0_FILE)
    write_record_once(round0_file, record, "Round 0")
    loop = with_identity(
        loop.model_copy(
            update={
                "round0": FileRecord(
                    path=str(round0_file.path), sha256=sha256_at(round0_file)
                )
            }
        )
    )
    try:
        write_record_once(canonical(LOOP_FILE, root / LOOP_FILE), loop, "the loop")
    except ValueError:
        round0_file.path.unlink()
        raise

    print("\n".join(round0_lines(loop, record)))


@named("shadow")
def shadow(loop: Path, shadow: Sequence[Sequence[str]]) -> None:
    """Choose the shadow model once, after the locks left it open: the same Tune-side comparison over the loop's pinned baseline Tune runs and the pairs given now, written once at the root, refused while a shadow stands or once the lock exists.

    Args:
        loop: the loop record.
        shadow: per shadow model, its name then random=RUNS keyword=RUNS, the first named winning a tie.
    """

    frame = Frame(given_path(loop))
    frame.require_unlocked()
    out = canonical(SHADOW_FILE, Path(frame.loop.root) / SHADOW_FILE)
    if frame.shadow is not None:
        raise ValueError(
            f"{out.where}: a shadow model stands already; the choice is made once"
        )

    require_absent(out, "the shadow record")
    strata = {stratum: frame.loop.splits[stratum] for stratum in STRATA}
    locks_file = canonical(LOCKS_FILE, Path(frame.loop.locks.path))
    locked_runs = {
        stratum: under(
            locks_file, f"tune.{stratum}", Path(frame.locks.tune[stratum].path)
        )
        for stratum in STRATA
    }
    own = pair_of(
        locked_runs,
        strata,
        frame.loop.baseline,
        "the locks' Tune runs",
        frame.loop.vocabulary,
    )
    for stratum in STRATA:
        require_same_runs(
            dict(own.files[stratum]),
            frame.loop.runs[stratum],
            locked_runs[stratum].where,
            f"the loop's Round-0 Tune_{stratum} runs",
        )

    chosen = shadow_lock(
        strata,
        own,
        shadow_pairs(shadow, strata, frame.loop.baseline, frame.loop.vocabulary),
    )
    record = Shadow(
        loop=frame.loop.id,
        written_at=now(),
        baseline=frame.loop.baseline,
        shadow=chosen,
    )
    write_record_once(out, record, "the shadow record")
    for number, model in enumerate(chosen.models, 1):
        print(f"shadow {number}: score {cell(model.score)}")
    print(f"shadow model: {chosen_words(chosen)} ({chosen.rule})")


@named("selftest")
def selftest(loop: Path, val: Path, amount: str = str(DEFAULT_AMOUNT)) -> None:
    """Run the gate's three controls on the baseline's Round-0 Val records, once, after the locks and before the lock.

    Args:
        loop: the loop record.
        val: the baseline's Round-0 Runs record on Val.
        amount: how far over the highest negative each positive's overall is set, in (0, 1].

    Raises:
        ValueError: a control failed, the record written all the same.
    """

    val_given = existing_file(val)
    frame = Frame(given_path(loop))
    frame.require_unlocked()
    out = selftest_path(frame.loop, FIND)
    require_absent(out, "the self-test")
    lift = probability_of_text(amount, f"--amount {amount}")
    loaded = load_runs(
        val_given,
        frame.loop.splits["val"].units_sha256,
        frame.loop.baseline,
        frame.loop.vocabulary,
    )
    held = baseline_val_readings(loaded, frame.loop, FIND)
    test = selftest_of(FIND, frame.loop, frame.round0, held, lift)
    write_record_once(out, test, "the self-test")
    print(selftest_text(test), end="")
    if not test.passes:
        raise ValueError("a control failed; the gate is not ready for Round 1")


@named("select")
def select(loop: Path, incumbent: Path, candidate: Sequence[Path]) -> None:
    """Score the incumbent and every validated candidate on Tune while the find section is open, after the self-test, and select, once per round.

    Args:
        loop: the loop record.
        incumbent: the incumbent's Candidate record.
        candidate: a Candidate record per candidate.
    """

    incumbent_given = existing_file(incumbent)
    candidates = [existing_file(path) for path in candidate]
    frame = Frame(given_path(loop))
    frame.require_unlocked()
    section = FIND
    status = frame.open_status(section)
    require_selftest(frame, section)
    out = selection_path(frame.loop, frame.next_round, section)
    require_absent(out, f"round {frame.next_round}'s {section} selection")
    standing = frame.standing(section)
    incumbent_record, incumbent_file = candidate_of(incumbent_given)
    require_incumbent(incumbent_file, status, incumbent_given)
    loads, held = tune_loads(
        incumbent_record, incumbent_given, frame.loop, incumbent_file, section
    )
    require_pinned_tune(loads, standing.tune_runs)
    incumbent_entry = tune_entry(
        section, frame.loop, incumbent_file, loads, held, None, None, None
    )
    if not close(incumbent_entry.tune.score, standing.tune_score):
        raise ValueError(
            f"{incumbent_given.where}: the incumbent's Tune runs score "
            f"{incumbent_entry.tune.score}, not the pinned {standing.tune_score}"
        )

    entries: list[TuneEntry] = []
    for given in candidates:
        record, file = candidate_of(given)
        validation = passing_validation(frame, section, file, status, given)
        loads, readings = tune_loads(record, given, frame.loop, file, section)
        entries.append(
            tune_entry(
                section,
                frame.loop,
                file,
                loads,
                readings,
                held,
                FileRecord(path=str(validation.path), sha256=sha256_at(validation)),
                shadow_files(record, given, frame.loop, file, frame.shadow),
            )
        )

    selection = selection_of(
        frame.loop.id, frame.next_round, section, incumbent_entry, entries
    )
    write_record_once(out, selection, f"round {frame.next_round}'s {section} selection")
    for entry in (incumbent_entry, *entries):
        scores = ", ".join(
            f"{stratum} {cell(entry.tune.strata[stratum].ap_comb)}"
            for stratum in STRATA
        )
        print(
            f"{file_place(entry.candidate.path)}: Tune_score {cell(entry.tune.score)} "
            f"(AP_comb {scores}, len_excess {cell(entry.tune.strata['random'].len_excess)}, "
            f"KL_neg {cell(entry.tune.kl.value)})"
        )
    print(f"round {frame.next_round} {section}: {selection_words(selection)}")


@named("validate")
def validate(loop: Path, baseline: Path, candidate: Path, tags: Path) -> None:
    """Check a proposer's output against the log's incumbent, its tags and the round's bundle, before the round's selection; a failed attempt is recorded and another may follow, a passing one is the last.

    Args:
        loop: the loop record.
        baseline: the question set the proposer was given, the incumbent.
        candidate: the proposer's question set file.
        tags: the proposer's Tags record.
    """

    names = {"baseline": baseline.stem, "candidate": candidate.stem}
    given = {
        "baseline": existing_file(baseline),
        "candidate": existing_file(candidate),
    }
    tags_given = record_file(tags)
    frame = Frame(given_path(loop))
    frame.require_unlocked()
    section = FIND
    status = frame.open_status(section)
    sets = {name: read_question_set(path) for name, path in given.items()}
    files = {name: file_of(names[name], sets[name], given[name].path) for name in given}
    require_incumbent(files["baseline"], status, given["baseline"])
    fixed = selection_path(frame.loop, frame.next_round, section)
    if is_file_at(fixed):
        raise ValueError(
            f"{fixed.where}: round {frame.next_round}'s {section} selection is already "
            "there; a validation is made before it"
        )

    for attempt in validation_attempts(
        frame.loop, frame.next_round, section, files["candidate"].sha256
    ):
        if read_record(Validation, attempt).valid:
            raise ValueError(f"{attempt.where}: already passes")

    out = next_validation_path(
        frame.loop, frame.next_round, section, files["candidate"].sha256
    )
    folder, bundle, table = require_bundle(frame, section, status)
    table_record = next(
        record for record in bundle.files if record.path == ERROR_TABLE_FILE
    )
    require_frozen_overall(
        sets["candidate"], frame.loop.vocabulary.overall, given["candidate"].where
    )
    validation: Validation = validation_of(
        section,
        frame.next_round,
        sets,
        read_record(Tags, tags_given),
        table,
        frame.loop,
        files,
        {
            "bundle": FileRecord(
                path=str(folder / BUNDLE_FILE),
                sha256=sha256_at(canonical(BUNDLE_FILE, folder / BUNDLE_FILE)),
            ),
            "error_table": FileRecord(
                path=str(folder / ERROR_TABLE_FILE), sha256=table_record.sha256
            ),
        },
    )
    write_record_once(out, validation, "the validation")
    for check in validation.checks:
        print(f"{check.name}: {'holds' if check.holds else 'FAILS'}")
        for problem in check.problems:
            print(f"  {problem_words(check, problem)}")
    print(
        f"candidate {'valid' if validation.valid else 'INVALID'}; written as {out.where}"
    )


@named("gate")
def gate(loop: Path, incumbent: Path, candidate: Path) -> None:
    """Run the Val gate on the round's admitted candidate, by the validation the selection admitted it by, once the round's Tune selection is there, once per round.

    Args:
        loop: the loop record.
        incumbent: the incumbent's Candidate record, with Val runs.
        candidate: the candidate's Candidate record, with Val runs.
    """

    incumbent_given = existing_file(incumbent)
    candidate_given = existing_file(candidate)
    frame = Frame(given_path(loop))
    frame.require_unlocked()
    section = FIND
    status = frame.open_status(section)
    out = gate_path(frame.loop, frame.next_round, section)
    require_absent(out, f"round {frame.next_round}'s {section} gate")
    incumbent_record, incumbent_file = candidate_of(incumbent_given)
    require_incumbent(incumbent_file, status, incumbent_given)
    candidate_record, file = candidate_of(candidate_given)
    selection, selection_file = admitted_selection(frame, status, file)
    entry = next(
        entry for entry in selection.candidates if entry.candidate.sha256 == file.sha256
    )
    validation_file = passing_validation(frame, section, file, status, candidate_given)
    if entry.validation is None or entry.validation.sha256 != sha256_at(
        validation_file
    ):
        raise ValueError(
            f"{validation_file.where}: not the validation the selection admitted the "
            "candidate by"
        )

    if candidate_record.val is None:
        raise ValueError(f"{candidate_given.where}: the candidate names no Val runs")

    candidate_val = load_runs(
        under(candidate_given, "val", candidate_record.val),
        frame.loop.splits["val"].units_sha256,
        file,
        frame.loop.vocabulary,
    )
    candidate_readings = exact_readings(candidate_val, frame.loop, section)
    incumbent_score, incumbent_readings, incumbent_loaded = incumbent_val(
        frame, section, incumbent_record, incumbent_given, incumbent_file
    )
    pinned: Pinned = pinned_of(frame.rounds, frame.round0, frame.loop, status)
    scores = {
        "candidate": val_of(section, frame.loop, candidate_val, candidate_readings),
        "incumbent": incumbent_score,
        "baseline": frame.round0.val[section],
    }
    reading = gate_of(
        section,
        frame.round0,
        frame.loop.splits["val"].measured_leaves[section],
        scores,
        candidate_readings,
        incumbent_readings,
        frame.loop.resamples,
        frame.loop.seed,
    )
    verdict = GateVerdict(
        loop=frame.loop.id,
        round=frame.next_round,
        written_at=now(),
        section=section,
        candidate=file,
        incumbent=incumbent_file,
        baseline=frame.loop.baseline,
        selection=FileRecord(
            path=str(selection_file.path), sha256=sha256_at(selection_file)
        ),
        validation=FileRecord(
            path=str(validation_file.path), sha256=sha256_at(validation_file)
        ),
        incumbent_pinned=pinned.incumbent_record,
        baseline_pinned=pinned.baseline_record,
        candidate_runs=candidate_val.files,
        incumbent_runs=incumbent_loaded.files,
        reading=reading,
    )
    write_record_once(out, verdict, f"round {frame.next_round}'s {section} gate")
    print(gate_text(verdict), end="")


@named("rounds append")
def rounds_append(loop: Path) -> None:
    """Append the next round from the find section's selection and gate at the round's places, each held to the loop's vocabulary before the log takes it, so a round no later command could read is never written.

    Args:
        loop: the loop record.
    """

    frame = Frame(given_path(loop))
    frame.require_unlocked()
    number = frame.next_round
    selections = {}
    verdicts = {}
    for section, status in frame.statuses().items():
        if status.status != "open":
            continue

        selection_file = selection_path(frame.loop, number, section)
        if not is_file_at(selection_file):
            raise ValueError(
                f"{selection_file.where}: no selection for round {number}; select writes "
                "it"
            )

        selection = read_record(Selection, selection_file)
        require_known_leaves(selection, frame.loop.vocabulary, selection_file.where)
        selections[section] = (selection, selection_file)
        gate_file = gate_path(frame.loop, number, section)
        if is_file_at(gate_file):
            verdict = read_record(GateVerdict, gate_file)
            require_known_leaves(verdict, frame.loop.vocabulary, gate_file.where)
            verdicts[section] = (verdict, gate_file)

    record = round_of(frame.rounds, frame.loop, frame.round0, selections, verdicts)
    append_round(
        canonical(ROUNDS_FILE, Path(frame.loop.rounds_path)), record, frame.loop
    )
    for section, played in record.sections.items():
        name = "-" if played.candidate is None else file_place(played.candidate.path)
        print(
            f"round {record.round} {section}: {played.outcome}, candidate {name}, incumbent "
            f"after {file_place(played.incumbent_after.path)}"
        )


@named("rounds status")
def rounds_status(loop: Path) -> None:
    """Print where the loop stands.

    Args:
        loop: the loop record.
    """

    frame = Frame(given_path(loop))
    for section, status in frame.statuses().items():
        print(
            f"{section}: {status.status} ({status_words(status)}), incumbent "
            f"{file_place(status.incumbent.path)}"
        )


@named("rounds verify")
def rounds_verify(loop: Path) -> None:
    """Re-hash every picked candidate file against the log.

    Args:
        loop: the loop record.

    Raises:
        ValueError: a picked file moved, each named on its own line first.
    """

    frame = Frame(given_path(loop))
    moved = moved_files(frame.rounds)
    for line in moved:
        print(line)
    if moved:
        raise ValueError(
            f"{len(moved)} picked candidate file(s) moved since the log recorded them"
        )

    print(f"ok: {len(frame.rounds)} rounds, every picked candidate file as recorded")


@named("tradeoff")
def tradeoff(loop: Path, candidate: Path) -> None:
    """Write the winner's recall and precision grid on its logged Tune and Val runs, once and before the lock.

    Args:
        loop: the loop record.
        candidate: the winner's Candidate record, with Val runs.
    """

    candidate_given = existing_file(candidate)
    frame = Frame(given_path(loop))
    frame.require_unlocked()
    section = FIND
    status = frame.statuses()[section]
    if status.status != "frozen":
        raise ValueError(
            f"{section} is open ({status_words(status)}); the trade-off is read for a "
            "frozen section's winner"
        )

    out = tradeoff_path(frame.loop, section)
    require_absent(out, f"the {section} trade-off")
    record, file = candidate_of(candidate_given)
    require_incumbent(file, status, candidate_given)
    loads, readings = tune_loads(record, candidate_given, frame.loop, file, section)
    require_pinned_tune(loads, frame.standing(section).tune_runs)
    _, val_readings, val = incumbent_val(frame, section, record, candidate_given, file)
    scored: dict[ScoredSplit, Loaded] = {**loads, "val": val}
    files = {
        split: {
            view: list(runs)
            for view, runs in loaded.files.items()
            if view in VIEWS_OF[section]
        }
        for split, loaded in scored.items()
    }
    trade_off = trade_off_of(
        frame.loop, section, file, files, {**readings, "val": val_readings}
    )
    write_record_once(out, trade_off, f"the {section} trade-off")
    print(f"{'split':<9}{'view':<13}{'threshold':>10}{'precision':>11}{'recall':>8}")
    for row in trade_off.rows:
        print(
            f"{row.split:<9}{row.view:<13}{row.threshold:>10.2f}{cell(row.precision):>11}"
            f"{cell(row.recall):>8}"
        )


@named("lock")
def lock(loop: Path, operating_threshold: str) -> None:
    """Write the lock once the loop froze, at the loop's lock path, once, from the find section's trade-off at its place.

    Args:
        loop: the loop record.
        operating_threshold: the operating threshold the classifier ships with.
    """

    given = given_path(loop)
    frame = Frame(given)
    lock_file = canonical(LOCK_FILE, Path(frame.loop.lock_path))
    require_absent(lock_file, "the lock")
    thresholds = {FIND: threshold_of(operating_threshold)}
    trade_offs = {}
    for section in SECTIONS:
        trade_off = tradeoff_path(frame.loop, section)
        if not is_file_at(trade_off):
            raise ValueError(
                f"{trade_off.where}: no {section} trade-off; tradeoff writes it"
            )

        trade_offs[section] = (read_record(TradeOff, trade_off), trade_off)

    record = lock_of(
        frame.loop, frame.round0, frame.rounds, thresholds, trade_offs, given.where
    )
    write_record_once(lock_file, record, "the lock")
    for section, locked in record.sections.items():
        print(
            f"{section}: winner {file_place(locked.winner.path)} "
            f"(round {locked.winner_round}), Val gain "
            f"{locked.val_gain:+.4f}, operating threshold {locked.operating_threshold:g}"
        )


@named("replay")
def replay(loop: Path, sealed: Path, questions: Path) -> None:
    """Score the sealed set once, under the lock: the find section's verdict and the curve's Sealed column, at the loop's replay path.

    Args:
        loop: the loop record.
        sealed: the SealedRuns record.
        questions: the question set file whose names a reason prints a leaf by; any other leaf prints by its position.
    """

    names = names_of(question_source(questions).texts).questions
    sealed_given = record_file(sealed)
    frame = Frame(given_path(loop))
    replay_file = canonical(REPLAY_FILE, Path(frame.loop.replay_path))
    require_absent(replay_file, "the replay")
    lock_file = canonical(LOCK_FILE, Path(frame.loop.lock_path))
    locked = read_identified(Lock, lock_file, "the lock")
    gains = require_lock(
        locked, lock_file, frame.loop, frame.round0, frame.rounds, frame.statuses()
    )
    runs = read_record(SealedRuns, sealed_given)
    played = played_picks(frame.rounds)
    require_picks(runs, sealed_given, played)

    units_sha256 = frame.loop.sealed.units_sha256
    vocabulary = frame.loop.vocabulary
    asked = asked_under(frame)
    baseline = load_runs(
        under(sealed_given, "baseline", runs.baseline),
        units_sha256,
        frame.loop.baseline,
        vocabulary,
    )
    require_asked_under(baseline, asked)
    picks: dict[tuple[int, Section], Loaded] = {}
    column: dict[tuple[int, Section], float | None] = {}
    for number, pick in enumerate(runs.picks, start=1):
        key = (pick.round, pick.section)
        loaded = load_runs(
            listed(sealed_given, "picks", number, pick.runs),
            units_sha256,
            played[key],
            vocabulary,
        )
        require_asked_under(loaded, asked)
        picks[key] = loaded
        column[key] = section_ap_under(
            exact_readings(loaded, frame.loop, pick.section),
            measured_leaves_of(baseline.split.truth, vocabulary.leaves),
            None,
        )

    verdicts = {}
    for section, section_lock in locked.sections.items():
        before = exact_readings(baseline, frame.loop, section)
        if section_lock.winner_round == 0:
            after = before
            chars = {
                "baseline": baseline.chars[section],
                "winner": baseline.chars[section],
            }
        else:
            loaded = picks[(section_lock.winner_round, section)]
            after = exact_readings(loaded, frame.loop, section)
            chars = {
                "baseline": baseline.chars[section],
                "winner": loaded.chars[section],
            }

        verdicts[section] = sealed_verdict(
            section,
            section_lock,
            gains[section],
            frame.loop,
            baseline.split,
            {"baseline": before, "winner": after},
            chars,
        )

    record = replay_of(
        frame.loop, lock_file, frame.round0, frame.rounds, verdicts, column
    )
    write_record_once(replay_file, record, "the replay")
    print(table_of(record.curve))
    for section, verdict in verdicts.items():
        reasons = sealed_reasons(verdict, names)
        print(f"{section}: {verdict.verdict}; " + "; ".join(reasons))


@named("brief")
def brief(
    loop: Path,
    incumbent: Path,
    salt_file: Path,
    questions: Path,
    threshold: str = str(REPORT_THRESHOLD),
) -> None:
    """Write the round's one bundle from the incumbent's Tune errors, at the round's place, while the find section is open.

    Args:
        loop: the loop record.
        incumbent: the incumbent's Candidate record.
        salt_file: the per-loop salt, outside the bundle.
        questions: the question set file whose names the briefs print a stored question or leaf by; any other prints by its position.
        threshold: the error table's threshold, in [0, 1].
    """

    names = names_of(question_source(questions).texts).questions
    incumbent_given = existing_file(incumbent)
    salt_given = existing_file(salt_file)
    require_tune_side(salt_given)
    table_threshold = probability_of_text(threshold, f"--threshold {threshold}")
    given = given_path(loop)
    frame = Frame(given)
    frame.require_unlocked()
    out = canonical(BUNDLE_DIR, bundle_dir(frame.loop, frame.next_round))
    require_absent(out, f"round {frame.next_round}'s bundle")
    section = FIND
    status = frame.statuses()[section]
    if status.status != "open":
        raise ValueError("the section is frozen: the loop is over, no brief is written")

    try:
        salt = read_input(salt_given).decode("utf-8").strip()
    except UnicodeDecodeError:
        refuse(ValueError(f"{salt_given.where}: the salt is not UTF-8 text"))

    if salt == "":
        raise ValueError(f"{salt_given.where}: the salt is blank")

    readings: dict[Stratum, dict[View, Reading]] = {stratum: {} for stratum in STRATA}
    record, file = candidate_of(incumbent_given)
    require_incumbent(file, status, incumbent_given)
    history = history_of(frame.rounds)
    sections = {section: SectionBrief(file, history[section])}
    for stratum in STRATA:
        runs = under(incumbent_given, f"tune.{stratum}", record.tune[stratum])
        require_tune_side(*run_paths(runs).every_file())

    loads, held = tune_loads(record, incumbent_given, frame.loop, file, section)
    require_pinned_tune(loads, frame.standing(section).tune_runs)
    for stratum in STRATA:
        if (
            sessions_sha256(loads[stratum].split.sessions)
            != frame.loop.splits[stratum].sessions_sha256
        ):
            raise ValueError(
                f"{loads[stratum].where}: the {stratum} sessions are not the set the "
                "loop checked disjoint from Val and Sealed"
            )

        readings[stratum].update(held[stratum])

    table = error_table(readings, salt, table_threshold)
    bundle = write_bundle(
        out,
        loop=frame.loop,
        round_number=frame.next_round,
        salt=salt_given,
        table=table,
        sections=sections,
        where=given.where,
        names=names,
    )
    print(
        f"round {bundle.round}'s bundle: {len(bundle.files)} files, "
        f"{len(table.rows)} error rows"
    )


@named("curve")
def curve(loop: Path, replay: Path | None = None) -> None:
    """Print the curve, the Sealed column from the replay when given.

    Args:
        loop: the loop record.
        replay: the Replay record, for the Sealed column.
    """

    frame = Frame(given_path(loop))
    if replay is not None:
        given = given_path(replay)
        require_record_shape(given, "a record")
        replayed = read_record(Replay, given)
        same_loop(frame.loop, replayed.loop, given.where)
        require_known_leaves(replayed, frame.loop.vocabulary, given.where)
        print(table_of(replayed.curve), end="")
        return

    print(table_of(points_of(frame.round0, rounds=frame.rounds)), end="")

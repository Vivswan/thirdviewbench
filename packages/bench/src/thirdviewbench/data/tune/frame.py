"""What every command of the tune loop works under: the loop as a Frame, read and verified before an input is touched, and the readings a command makes under it.

A Frame opens loop.json, its Round 0, the Tune-only locks it pins, the shadow record when one is
written, the rounds log walked from Round 0 against every hashed record it names, and the lock
when it is written. The readers below load the operator's Runs and Candidate records against a
frozen split, score them under the loop's runs policy or, before Round 0, under the locks' own,
and hold an incumbent's runs and figures to the records the log pinned them in.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from thirdviewbench.contracts.tune.brief import Bundle, ErrorTable
from thirdviewbench.contracts.tune.gate import Selection, SelfTest, TuneEntry
from thirdviewbench.contracts.tune.inputs import (
    Candidate,
    CandidateFile,
    FileRecord,
    RunFile,
    Vocabulary,
)
from thirdviewbench.contracts.tune.locks import Lock, Locks, Shadow, ShadowLock
from thirdviewbench.contracts.tune.loop import Loop, Round0, SplitRecord
from thirdviewbench.contracts.tune.rounds import RoundRecord, SectionStatus
from thirdviewbench.contracts.tune.score import SectionScore, ValScore
from thirdviewbench.contracts.tune.words import (
    ERROR_TABLE_FILE,
    SCORED_SPLITS,
    ScoredSplit,
    SplitName,
)
from thirdviewbench.data.tune.access import (
    Loaded,
    candidate_file,
    load_runs,
    read_audit,
    read_split,
    run_paths,
)
from thirdviewbench.data.tune.constants import (
    FIND,
    SECTIONS,
    STRATA,
    VIEWS,
    VIEWS_OF,
    Section,
    Stratum,
    View,
)
from thirdviewbench.data.tune.locks import TuneRuns, models_of
from thirdviewbench.data.tune.loop import (
    BUNDLE_FILE,
    LOCK_FILE,
    LOCKS_FILE,
    LOOP_FILE,
    ROUND0_FILE,
    ROUNDS_FILE,
    SHADOW_FILE,
    bundle_dir,
    read_locks,
    read_loop,
    require_known_leaves,
    require_same_files,
    require_same_runs,
    same_loop,
    selection_path,
    selftest_path,
    sessions_sha256,
    validation_attempts,
)
from thirdviewbench.data.tune.reading import Reading, mean_of
from thirdviewbench.data.tune.rounds import (
    Standing,
    best_of,
    pinned_of,
    read_rounds,
    require_log,
    require_selection,
    require_validation_record,
    standings_of,
    status_words,
    statuses_of,
)
from thirdviewbench.data.tune.score import (
    kl_penalty,
    measured_leaves_of,
    no_kl,
    section_score,
    tune_score,
    val_score,
)
from thirdviewbench.data.tune.shapes import Split
from thirdviewbench.data.tune.spreads import (
    baseline_reading,
    baseline_tune_reading,
    exact_reading,
)
from thirdviewbench.data.tune.util import (
    GivenPath,
    canonical,
    exists_at,
    is_file_at,
    read_identified,
    read_record,
    require_record_shape,
    require_tune_side,
    sha256_at,
    under,
)
from thirdviewbench.readers.refused import one_line


class Frame:
    """What every command after Round 0 works under.

    The loop, verified, its Round 0, the Tune-only locks it pins, its log walked from Round 0
    against every hashed record it names, and the lock when it is written, its id its own and the
    log the one it pinned.

    Attributes:
        loop: the loop record.
        round0: Round 0's record.
        locks: the Tune-only locks the loop was frozen under.
        shadow: the shadow model as it stands, from the locks or the later shadow record, None while none is chosen.
        rounds: the log so far.
        locked: whether the loop's lock is written.
    """

    def __init__(self, given: GivenPath) -> None:
        """Read and verify the loop given, then its Round 0, its locks, its log and its lock, each file under the root by its fixed name.

        The loop is the record as the argument named it, so every refusal of the loop carries
        that name and never a resolved one.

        Raises:
            ValueError: the loop is no record file; the loop, Round 0, the locks or the log are refused; a record names a leaf outside the loop's vocabulary; the log is not
                what its records give; the lock's id is not its own; or the log is not the one the lock pinned.
        """

        require_record_shape(given, "a record")
        self.loop = read_loop(given)
        round0 = canonical(ROUND0_FILE, Path(self.loop.round0.path))
        self.round0 = read_record(Round0, round0)
        require_known_leaves(self.round0, self.loop.vocabulary, round0.where)
        self.locks = read_locks(canonical(LOCKS_FILE, Path(self.loop.locks.path)))
        self.shadow: ShadowLock | None = (
            self.locks.shadow if self.locks.shadow.chosen is not None else None
        )
        shadow = canonical(SHADOW_FILE, Path(self.loop.root) / SHADOW_FILE)
        if exists_at(shadow):
            later = read_record(Shadow, shadow)
            same_loop(self.loop, later.loop, shadow.where)
            if self.shadow is not None:
                raise ValueError(
                    f"{shadow.where}: a shadow model stands in the locks already"
                )

            self.shadow = later.shadow

        rounds = canonical(ROUNDS_FILE, Path(self.loop.rounds_path))
        self.rounds: list[RoundRecord] = read_rounds(rounds, self.loop)
        require_log(self.rounds, self.loop, self.round0)
        lock = canonical(LOCK_FILE, Path(self.loop.lock_path))
        self.locked = exists_at(lock)
        if self.locked:
            locked = read_identified(Lock, lock, "the lock")
            same_loop(self.loop, locked.loop, lock.where)
            if not is_file_at(rounds):
                raise ValueError(f"{rounds.where}: is gone since the lock")

            if sha256_at(rounds) != locked.rounds.sha256:
                raise ValueError(f"{rounds.where}: has changed since the lock")

    @property
    def next_round(self) -> int:
        """The round the log plays next."""

        return len(self.rounds) + 1

    def statuses(self) -> dict[Section, SectionStatus]:
        """The find section's status, keyed by section."""

        return statuses_of(self.rounds, self.loop)

    def open_status(self, section: Section) -> SectionStatus:
        """The find section's status, open.

        Raises:
            ValueError: the find section is frozen.
        """

        status = self.statuses()[section]
        if status.status != "open":
            raise ValueError(
                f"{section} is frozen ({status_words(status)}) and plays no round"
            )

        return status

    def require_unlocked(self) -> None:
        """Refuse a command that plays a round, or writes a record a round rests on, once the lock is written.

        Raises:
            ValueError: the loop is locked.
        """

        if self.locked:
            raise ValueError(
                f"{LOCK_FILE}: the loop is locked; no round is played after it"
            )

    def standing(self, section: Section) -> Standing:
        """Where the loop stands after the log: its incumbent's pinned Tune runs and score and what its next verdict is held to."""

        return standings_of(self.rounds, self.loop, self.round0)[section]


def candidate_of(given: GivenPath) -> tuple[Candidate, CandidateFile]:
    """The Candidate record given and its question set file, paths resolved from the record's folder and placed under it."""

    candidate: Candidate = read_record(Candidate, given)
    file = candidate_file(
        candidate.name, under(given, "questions", candidate.questions)
    )

    return candidate, file


def require_incumbent(
    file: CandidateFile, status: SectionStatus, given: GivenPath
) -> None:
    """Refuse a question set file that is not the log's incumbent.

    Raises:
        ValueError: the shas differ, one line by the record's place, nothing of either record.
    """

    if file.sha256 != status.incumbent.sha256:
        raise ValueError(f"{given.where}: is not the log's incumbent")


def exact_readings(loaded: Loaded, loop: Loop, section: Section) -> dict[View, Reading]:
    """Under the find call, the mean of exactly the runs the loop's policy reads."""

    return {
        view: exact_reading(
            loaded.readings.get(view, []),
            loop.reading_runs[view],
            view,
            loaded.where,
        )
        for view in VIEWS_OF[section]
    }


def baseline_val_readings(
    loaded: Loaded, loop: Loop, section: Section
) -> dict[View, Reading]:
    """Under the find call, the baseline's Val reading from the Round-0 runs the loop pinned, file for file in run order."""

    require_same_runs(
        loaded.files,
        loop.runs["val"],
        loaded.where,
        "the loop's Round-0 baseline Val runs",
    )

    return {
        view: baseline_reading(
            loaded.readings.get(view, []), view, loop.reading_runs[view], loaded.where
        )
        for view in VIEWS_OF[section]
    }


def split_record(
    name: SplitName, split: Split, units: GivenPath, leaves: Sequence[str]
) -> SplitRecord:
    """The split as the loop freezes it, its measured leaves among the vocabulary's `leaves` read off the labels, keyed by the find section."""

    return SplitRecord(
        name=name,
        units=str(units.path),
        units_sha256=split.sha256,
        count=split.count,
        sessions=len(set(split.sessions)),
        sessions_sha256=sessions_sha256(split.sessions),
        positives=split.positives,
        measured_leaves={
            section: measured_leaves_of(split.truth, leaves) for section in SECTIONS
        },
    )


def baseline_tune_readings(
    loaded: Loaded, loop: Loop, section: Section
) -> dict[View, Reading]:
    """Under the find call, the baseline's Tune reading under the baseline rule: the first reading runs of a list holding between the reading runs and the baseline's Val count."""

    return {
        view: baseline_tune_reading(
            loaded.readings.get(view, []),
            view,
            loop.reading_runs[view],
            len(loop.runs["val"][view]),
            loaded.where,
        )
        for view in VIEWS_OF[section]
    }


def tune_readings(
    loaded: Loaded, loop: Loop, file: CandidateFile, section: Section
) -> dict[View, Reading]:
    """Under the find call, a question set's Tune reading: the baseline's under the baseline rule, a candidate's the mean of exactly the runs the policy reads."""

    if file.sha256 == loop.baseline.sha256:
        return baseline_tune_readings(loaded, loop, section)

    return exact_readings(loaded, loop, section)


def scored_section(
    section: Section,
    loaded: Loaded,
    readings: Mapping[View, Reading],
    loop: Loop,
    measured: Sequence[str],
) -> SectionScore:
    """The find section's score on the loaded split under the loop's characters."""

    return section_score(
        section,
        readings,
        loop.reading_runs,
        measured,
        loaded.split.sha256,
        loaded.chars[section],
        loop.chars[section],
    )


def tune_loads(
    candidate: Candidate,
    given: GivenPath,
    loop: Loop,
    file: CandidateFile,
    section: Section,
) -> tuple[dict[Stratum, Loaded], dict[Stratum, dict[View, Reading]]]:
    """A question set's Tune runs loaded per stratum against the loop's frozen strata, and its readings under the policy.

    Each Runs record is placed under the Candidate record given; the baseline reads under the
    baseline rule, a candidate under the exact rule.
    """

    loads = {}
    readings = {}
    for stratum in STRATA:
        split = loop.splits[stratum]
        loaded = load_runs(
            under(given, f"tune.{stratum}", candidate.tune[stratum]),
            split.units_sha256,
            file,
            loop.vocabulary,
        )
        loads[stratum] = loaded
        readings[stratum] = tune_readings(loaded, loop, file, section)

    return loads, readings


def shadow_files(
    candidate: Candidate,
    given: GivenPath,
    loop: Loop,
    file: CandidateFile,
    shadow: ShadowLock | None,
) -> dict[Stratum, dict[View, list[RunFile]]] | None:
    """The candidate's shadow-model run files by hash when it names them, None when it names none.

    The runs are Tune-side, under the shadow model that stands by name and by the models its calls
    name, asked under the candidate's file, and covered by the strata's units files.

    Raises:
        ValueError: no shadow model stands, the runs are under another model than the one that stands, or a run is refused as any Tune run is.
    """

    if candidate.shadow is None:
        return None

    if shadow is None:
        raise ValueError(
            f"{given.where}: names shadow runs where the loop has no shadow model yet; "
            "the shadow command chooses one"
        )

    chosen = next(model for model in shadow.models if model.name == shadow.chosen)
    if candidate.shadow.model != chosen.name:
        raise ValueError(
            f"{given.where}: names shadow runs under another model than the locked one"
        )

    files = {}
    for stratum in STRATA:
        runs = under(given, f"shadow.tune.{stratum}", candidate.shadow.tune[stratum])
        require_tune_side(*run_paths(runs).every_file())
        loaded = load_runs(
            runs, loop.splits[stratum].units_sha256, file, loop.vocabulary
        )
        if list(loaded.models) != list(chosen.requested_models):
            raise ValueError(
                f"{runs.where}: the shadow runs name other models than the locked shadow "
                "model's"
            )

        files[stratum] = loaded.files

    return files


def require_asked_alike(loads: Mapping[ScoredSplit, Loaded]) -> None:
    """Refuse Round-0 loads whose Tune strata and Val were asked under different characters or prompts files: one loop freezes one way of asking.

    Raises:
        ValueError: a Tune stratum's characters or prompts file differ from Val's, by kind alone.
    """

    if any(loads[name].chars != loads["val"].chars for name in SCORED_SPLITS):
        raise ValueError(
            "the baseline's Tune and Val runs were asked under different characters"
        )
    if any(
        loads[name].prompts_sha256 != loads["val"].prompts_sha256
        for name in SCORED_SPLITS
    ):
        raise ValueError(
            "the baseline's Tune and Val runs were asked under different prompts files"
        )


def asked_under(frame: Frame) -> str:
    """The prompts file the loop was asked under, by sha256: read off the first pinned Round-0 Val run of the find call, the records file held to its pinned hash and the Val units file to the frozen split's.

    Round 0 froze the baseline's Val and Tune runs under one prompts file, and every later
    reading was compared with the incumbent's under it, so the loop's identity is that of its
    pinned Val runs.

    Raises:
        ValueError: the units file or the records file is not the pinned one by hash, or the run is refused as any run is, by the loop record's field and the kind.
    """

    loop = frame.loop
    loop_file = canonical(LOOP_FILE, Path(loop.root) / LOOP_FILE)
    frozen = loop.splits["val"]
    units = under(loop_file, "splits.val.units", Path(frozen.units))
    if sha256_at(units) != frozen.units_sha256:
        raise ValueError(f"{units.where}: names a units file of another hash")

    pinned = loop.runs["val"][FIND][0]
    records = under(loop_file, "runs.val.find.0.records", Path(pinned.records.path))
    audit = read_audit(records, read_split(units, loop.vocabulary))
    if audit.files.records.sha256 != pinned.records.sha256:
        raise ValueError(f"{records.where}: not the pinned Round-0 Val run by hash")

    return audit.prompts_sha256


def require_asked_under(loaded: Loaded, asked: str) -> None:
    """Refuse Sealed runs asked under another prompts file than the loop's Val runs, so no Sealed figure meets a pinned Val gain across prompts files.

    Raises:
        ValueError: the hashes differ, by the Runs record's place and the kind alone.
    """

    if loaded.prompts_sha256 != asked:
        raise ValueError(
            f"{loaded.where}: asked under another prompts file than the loop's Val runs"
        )


def require_pinned_tune(
    loads: Mapping[Stratum, Loaded],
    pinned: Mapping[Stratum, Mapping[View, Sequence[RunFile]]],
) -> None:
    """Refuse an incumbent's Tune runs that are not the pinned ones, the loop's for the baseline, the log's for an accepted candidate.

    Raises:
        ValueError: a stratum's runs differ.
    """

    for stratum in STRATA:
        require_same_runs(
            loads[stratum].files,
            pinned[stratum],
            loads[stratum].where,
            f"the incumbent's logged Tune_{stratum} runs",
        )


def tune_entry(
    section: Section,
    loop: Loop,
    file: CandidateFile,
    loads: Mapping[Stratum, Loaded],
    readings: Mapping[Stratum, Mapping[View, Reading]],
    incumbent: Mapping[Stratum, Mapping[View, Reading]] | None,
    validation: FileRecord | None,
    shadow_runs: Mapping[Stratum, Mapping[View, Sequence[RunFile]]] | None,
) -> TuneEntry:
    """A question set's Tune entry.

    Its run files by hash, the passing validation that admitted it, None for the incumbent, its
    shadow-model run files when it has them, its score per stratum and Tune_score, the KL against
    the incumbent's readings, 0 when it is the incumbent.

    Raises:
        ValueError: the strata carry different characters or were asked under different prompts files, by the first stratum's Runs record as placed.
    """

    chars = {loads[stratum].chars[section] for stratum in STRATA}
    if len(chars) != 1:
        raise ValueError(
            f"{loads[STRATA[0]].where}: asked under other {section} characters than "
            "the other Tune stratum's runs"
        )
    if len({loads[stratum].prompts_sha256 for stratum in STRATA}) != 1:
        raise ValueError(
            f"{loads[STRATA[0]].where}: asked under another prompts file than the other "
            "Tune stratum's runs"
        )

    strata = {
        stratum: scored_section(
            section,
            loads[stratum],
            readings[stratum],
            loop,
            loop.splits[stratum].measured_leaves[section],
        )
        for stratum in STRATA
    }
    kl = (
        no_kl(section)
        if incumbent is None
        else kl_penalty(section, readings, incumbent)
    )

    return TuneEntry(
        candidate=file,
        validation=validation,
        validated=validation is not None,
        runs={stratum: dict(loads[stratum].files) for stratum in STRATA},
        shadow_runs=None
        if shadow_runs is None
        else {
            stratum: {view: list(files) for view, files in shadow_runs[stratum].items()}
            for stratum in STRATA
        },
        tune=tune_score(section, strata, kl),
    )


def val_of(
    section: Section, loop: Loop, loaded: Loaded, readings: Mapping[View, Reading]
) -> ValScore:
    """A question set's Val score on the loaded Val split."""

    return val_score(
        section,
        scored_section(
            section, loaded, readings, loop, loop.splits["val"].measured_leaves[section]
        ),
    )


def incumbent_val(
    frame: Frame,
    section: Section,
    incumbent: Candidate,
    given: GivenPath,
    file: CandidateFile,
) -> tuple[ValScore, dict[View, Reading], Loaded]:
    """The incumbent's Val score, readings and load.

    Its runs must be the pinned ones by hash, the loop's Round-0 runs for the baseline, the
    accepting verdict's for an accepted candidate, and must read, figure for figure, as the record
    they are pinned in has them.

    Raises:
        ValueError: the incumbent names no Val runs, its runs are not the pinned ones, or they no longer read as pinned.
    """

    loop = frame.loop
    status = frame.statuses()[section]
    if incumbent.val is None:
        raise ValueError(f"{given.where}: the incumbent names no Val runs")

    runs = under(given, "val", incumbent.val)
    loaded = load_runs(runs, loop.splits["val"].units_sha256, file, loop.vocabulary)
    pinned = pinned_of(frame.rounds, frame.round0, loop, status)
    if file.sha256 == loop.baseline.sha256:
        readings = baseline_val_readings(loaded, loop, section)
    else:
        require_same_runs(
            loaded.files, pinned.val_runs, runs.where, "the incumbent's logged Val runs"
        )
        readings = exact_readings(loaded, loop, section)

    score = val_of(section, loop, loaded, readings)
    if score != pinned.incumbent_val:
        raise ValueError(
            f"{runs.where}: the incumbent's Val runs read Val_score {score.score}, not "
            f"the pinned record's {pinned.incumbent_val.score}, figure for figure"
        )

    return score, readings, loaded


def locks_under(root: Path, baseline: CandidateFile, vocabulary: Vocabulary) -> Locks:
    """The Tune-only locks under the root, which Round 0 freezes the loop under: there, this root's, this baseline's, under the vocabulary its set declares, their Tune Runs records and units files still as hashed.

    Raises:
        ValueError: no locks, another root, baseline or vocabulary, or a pinned file moved.
    """

    given = canonical(LOCKS_FILE, root / LOCKS_FILE)
    if not is_file_at(given):
        raise ValueError(f"{given.where}: no locks; locks writes them before Round 0")

    locks = read_record(Locks, given)
    if locks.root != str(root):
        raise ValueError(f"{given.where}: the locks name another root")

    if locks.baseline.sha256 != baseline.sha256:
        raise ValueError(f"{given.where}: the locks read another baseline")

    if locks.vocabulary != vocabulary:
        raise ValueError(
            f"{given.where}: vocabulary: is not the one the baseline set declares; the "
            "locks were made under another"
        )

    require_same_files(
        list(locks.tune.values()), "a locked Tune Runs record", given.where
    )
    require_same_files(
        list(locks.units.values()), "a locked Tune units file", given.where
    )

    return locks


def pair_of(
    paths: Mapping[Stratum, GivenPath],
    strata: Mapping[Stratum, SplitRecord],
    baseline: CandidateFile,
    what: str,
    vocabulary: Vocabulary,
) -> TuneRuns:
    """A run pair of the baseline's on Tune as the locks read it.

    Every file on the Tune side, each stratum's Runs record loaded against the stratum's units
    file under the baseline's file and its vocabulary, read as the mean over every run listed, one
    set of models and one set of characters across the strata.

    Raises:
        ValueError: a path names a held-out folder, the strata disagree on the models, the characters or the prompts file, or a run is refused as any Tune run is.
    """

    loads = {}
    for stratum in STRATA:
        require_tune_side(*run_paths(paths[stratum]).every_file())
        loads[stratum] = load_runs(
            paths[stratum], strata[stratum].units_sha256, baseline, vocabulary
        )

    if loads["random"].chars != loads["keyword"].chars:
        raise ValueError(
            f"{what}: its two strata were asked under different characters"
        )
    if loads["random"].prompts_sha256 != loads["keyword"].prompts_sha256:
        raise ValueError(
            f"{what}: its two strata were asked under different prompts files"
        )

    return TuneRuns(
        readings={
            stratum: {view: mean_of(loads[stratum].readings[view]) for view in VIEWS}
            for stratum in STRATA
        },
        counts={
            stratum: {view: len(loads[stratum].readings[view]) for view in VIEWS}
            for stratum in STRATA
        },
        files={stratum: loads[stratum].files for stratum in STRATA},
        records={
            stratum: FileRecord(
                path=str(paths[stratum].path), sha256=sha256_at(paths[stratum])
            )
            for stratum in STRATA
        },
        chars=loads["random"].chars,
        prompts_sha256=loads["random"].prompts_sha256,
        models=models_of({stratum: loads[stratum].models for stratum in STRATA}, what),
    )


def passing_validation(
    frame: Frame,
    section: Section,
    file: CandidateFile,
    status: SectionStatus,
    given: GivenPath,
) -> GivenPath:
    """The candidate's passing validation for the find section and the round among its attempts: the first that reads as admitting it, a refusal naming the Candidate record as given.

    Raises:
        ValueError: no attempt is there, or none passes.
    """

    attempts = validation_attempts(frame.loop, frame.next_round, section, file.sha256)
    if not attempts:
        raise ValueError(
            f"{given.where}: no {section} validation for round {frame.next_round}; "
            "validate writes it"
        )

    problems = []
    for attempt in attempts:
        try:
            require_validation_record(
                FileRecord(path=str(attempt.path), sha256=sha256_at(attempt)),
                frame.loop,
                frame.next_round,
                section,
                file,
                status.incumbent,
                attempt.where,
            )
        except ValueError as error:
            problems.append(one_line(error))
            continue

        return attempt

    raise ValueError(
        f"{given.where}: none of its {len(attempts)} {section} validation attempt(s) "
        f"for round {frame.next_round} passes; the last: {problems[-1]}"
    )


def require_selftest(frame: Frame, section: Section) -> None:
    """Refuse a Tune selection before the find section's own self-test passed.

    Raises:
        ValueError: the self-test record is missing, of another loop, not of the find section, or failed.
    """

    given = selftest_path(frame.loop, section)
    if not is_file_at(given):
        raise ValueError(
            f"{given.where}: no {section} self-test; selftest writes it before any round"
        )

    test = read_record(SelfTest, given)
    same_loop(frame.loop, test.loop, given.where)
    if test.section != section:
        raise ValueError(f"{given.where}: the self-test is not {section}'s")

    if not test.passes:
        raise ValueError(
            f"{given.where}: the {section} self-test failed; the gate is not ready"
        )


def require_bundle(
    frame: Frame, section: Section, status: SectionStatus
) -> tuple[Path, Bundle, ErrorTable]:
    """The round's bundle, verified: this loop, this round, every listed file as hashed, the find section's incumbent the log's.

    Raises:
        ValueError: the bundle is missing, of another loop or round, a file moved, or the find section's incumbent is not the log's.
    """

    folder = bundle_dir(frame.loop, frame.next_round)
    given = canonical(BUNDLE_FILE, folder / BUNDLE_FILE)
    if not is_file_at(given):
        raise ValueError(
            f"{given.where}: no bundle for round {frame.next_round}; brief writes it"
        )

    bundle = read_record(Bundle, given)
    same_loop(frame.loop, bundle.loop, given.where)
    if bundle.round != frame.next_round:
        raise ValueError(
            f"{given.where}: the bundle is round {bundle.round}'s, not round "
            f"{frame.next_round}'s"
        )

    require_same_files(
        [
            FileRecord(path=str(folder / record.path), sha256=record.sha256)
            for record in bundle.files
        ],
        "a bundle file",
        given.where,
    )
    incumbent = bundle.incumbents.get(section)
    if incumbent is None or incumbent.sha256 != status.incumbent.sha256:
        raise ValueError(
            f"{given.where}: the bundle's {section} incumbent is not the log's"
        )

    table = read_record(
        ErrorTable, canonical(ERROR_TABLE_FILE, folder / ERROR_TABLE_FILE)
    )

    return folder, bundle, table


def admitted_selection(
    frame: Frame, status: SectionStatus, file: CandidateFile
) -> tuple[Selection, GivenPath]:
    """The round's one selection of the find section, which admits the candidate to Val: fitting the loop, the round and the log, advancing, and picking this file.

    Raises:
        ValueError: the selection is missing or does not fit, advances no candidate, or picked another file.
    """

    given = selection_path(frame.loop, frame.next_round, status.section)
    if not is_file_at(given):
        raise ValueError(
            f"{given.where}: no selection for round {frame.next_round}; select writes it"
        )

    selection = read_record(Selection, given)
    require_known_leaves(selection, frame.loop.vocabulary, given.where)
    require_selection(
        selection,
        given,
        frame.loop,
        frame.next_round,
        status,
        frame.standing(status.section),
    )
    picked, advances = best_of(selection)
    if not advances:
        raise ValueError(
            f"{given.where}: the selection advances no candidate; the round is rejected"
        )

    if picked.sha256 != file.sha256:
        raise ValueError(f"{given.where}: the selection picked another candidate")

    return selection, given

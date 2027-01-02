"""What the tune loop's tests share.

Synthetic readings with invented sessions and probabilities, stubs of the loop and the records the
log carries, each consistent with the checks the log recomputes, a scripted log, and hand-written
records, units and question set files in the audit's shape for the tests that read through the
library.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import yaml

from thirdviewbench.contracts.sessions import READER_RULE
from thirdviewbench.contracts.tune.brief import Bundle, Check, Problem, Validation
from thirdviewbench.contracts.tune.gate import (
    Bootstrap,
    GateReading,
    GateVerdict,
    Selection,
    TuneEntry,
)
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.loop import (
    Loop,
    Round0,
    SealedSplit,
    SplitRecord,
    TemplatePins,
)
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.contracts.tune.score import (
    KlPenalty,
    SectionNoise,
    SectionScore,
    TuneScore,
    ValScore,
    ViewNoise,
    ViewScore,
)
from thirdviewbench.contracts.tune.words import (
    ERROR_TABLE_FILE,
    SCORED_SPLITS,
    CheckName,
)
from thirdviewbench.data.tune.access import vocabulary_of
from thirdviewbench.data.tune.constants import (
    ACCEPT_PROBABILITY,
    FIND,
    LAMBDA_KL,
    OVERALL,
    QUESTION_SET_SUFFIX,
    SECTIONS,
    STRATA,
    VALIDATION_CHECKS,
    VIEWS,
)
from thirdviewbench.data.tune.loop import (
    BUNDLE_FILE,
    bundle_dir,
    with_identity,
)
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.round.brief import SHIPPED_TEMPLATES
from thirdviewbench.data.tune.rounds import round_of, statuses_of
from thirdviewbench.data.tune.shapes import QuestionSetFile, SectionTexts
from thirdviewbench.data.tune.util import (
    GivenPath,
    given_path,
    sha256_of,
    sha256_of_text,
)


def given(path: Path) -> GivenPath:
    """A path as a command would take it: its place the name as given, its path resolved, the one value the library's readers take."""

    return given_path(path)


def placed[K: str](paths: Mapping[K, Path]) -> dict[K, GivenPath]:
    """Every path of a table as given, keyed as it was."""

    return {name: given(path) for name, path in paths.items()}


def uuid_of(name: str) -> str:
    """A lowercase UUID-shaped id derived from an invented name, the same on every run: the readers hold a session and a turn id to that shape."""

    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:32]
    return (
        f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"
    )


def turn_uuid(index: int) -> str:
    """The invented turn id of the unit at `index`."""

    return uuid_of(f"u-{index:03d}")


# The constants from here on are built with uuid_of, so they sit below it rather than in a block after the imports.
# The invented sessions the synthetic splits spread their units over, UUID-shaped.
SESSIONS = tuple(
    uuid_of(name)
    for name in (
        "s-alpha",
        "s-beta",
        "s-gamma",
        "s-delta",
        "s-epsilon",
        "s-zeta",
        "s-eta",
        "s-theta",
    )
)

# One sha256-shaped string per invented file, and an invented loop id for records that meet no loop.
SHA = "ab" * 32
PROMPTS_SHA = "ef" * 32
LOOP_ID = "cd" * 32

# The leaves of the hand-written sets in their order, the production set's ten; a test that wants another vocabulary hands its own leaves to the writers.
LEAVES = (
    "too_long",
    "said_twice",
    "wrong_device",
    "too_dense",
    "in_pieces",
    "point_last",
    "hard_words",
    "unmarked_guess",
    "many_questions",
    "restated_rule",
)

# The overall as the hand-written sets declare it, the question and the class that means pushback.
OVERALL_CHOICE = ("object", "reply")

# What a scripted round does: a candidate accepted at the gate, one that advanced and was rejected, or one that lost at Tune.
Play = str

INCUMBENT_SCORE = 0.6
STEP = 0.05

# The KL penalty every scripted candidate pays on Tune, so an accepted one is held to its score without it from then on.
KL_STUB = 0.1


def truths_of(units: int, leaves: Sequence[str] = LEAVES) -> dict[str, np.ndarray]:
    """The labels of a synthetic split: every fourth unit a pushback, and its leaves spread so the first leaves are measured, the next anecdotal and the last unmeasured; the spread repeats past the tenth leaf, so an added leaf is measured."""

    overall = np.arange(units) % 4 == 0
    positives = np.flatnonzero(overall)
    truth = {OVERALL: overall}
    for number, leaf in enumerate(leaves):
        picked = np.zeros(units, dtype=bool)
        share = positives[: max(0, len(positives) - 2 * (number % len(LEAVES)))]
        picked[share] = True
        truth[leaf] = picked

    return truth


def leaves_of(truth: Mapping[str, np.ndarray]) -> tuple[str, ...]:
    """The leaves a synthetic truth carries, in its order: every question but the overall."""

    return tuple(question for question in truth if question != OVERALL)


def synthetic(
    seed: int,
    units: int = 48,
    quality: float = 0.4,
    sessions: Sequence[str] = SESSIONS,
    leaves: Sequence[str] = LEAVES,
) -> Reading:
    """A find reading with invented probabilities: a positive's taken from [quality, 1], a negative's from [0, 1 - quality], so a higher quality reads better."""

    generator = np.random.default_rng(seed)
    truth = truths_of(units, leaves)
    probability = {
        question: np.where(
            flags,
            quality + (1 - quality) * generator.random(units),
            (1 - quality) * generator.random(units),
        )
        for question, flags in truth.items()
    }

    return Reading(
        view=FIND,
        sessions=tuple(sessions[index % len(sessions)] for index in range(units)),
        uuids=tuple(turn_uuid(index) for index in range(units)),
        truth=truth,
        probability=probability,
        answered={question: np.ones(units, dtype=bool) for question in truth},
        prompts_sha256=PROMPTS_SHA,
    )


def leaf_text(leaf: str) -> str:
    """The yes-or-no question a hand-written set asks for a leaf: the restated rule's own, any other off its name."""

    if leaf == "restated_rule":
        return "Does reader 1 restate a standing rule about how replies are shown?"

    return f"Does reader 1 say the block is {leaf.replace('_', ' ')}?"


def question_set(
    *,
    leaves: Sequence[str] = LEAVES,
    overall: tuple[str, str] = OVERALL_CHOICE,
    **changes: str,
) -> dict:
    """A question set file's content in the audit's shape, short texts, the leaves and the overall question and class as given, a change given as place=text with the place as find__kind__name[__class]."""

    question, pushback = overall
    find_questions = {
        question: "What does reader 1 push back on: the chat reply, something outside the chat, or nothing?",
        **{leaf: leaf_text(leaf) for leaf in leaves},
        "fixed_after": "Did the work after the turn fix what reader 1 pushed back on?",
        "target_span": "Does the turn push back on the whole span rather than particular blocks?",
        "target": "Is block [{number}] one of the blocks the turn pushes back on?",
        "fix_ai": "Which block after the turn is the first to show the thing redone?",
    }
    content = {
        "find": {
            "overall": {"question": question, "choice": pushback},
            "leaves": list(leaves),
            "questions": find_questions,
            "choices": {
                question: {
                    pushback: "The chat reply itself.",
                    "artifact": "Something written outside the chat.",
                    "none": "Nothing shown.",
                },
                "fixed_after": {
                    "yes": "Redone as asked.",
                    "partial": "Redone in part.",
                    "ack": "Acknowledged, not redone.",
                    "no": "Neither.",
                    "n-a": "No work after the turn.",
                },
                "fix_ai": {
                    "block": "Block [{number}] is the first to show it redone.",
                    "none": "No block shows it redone.",
                },
            },
        },
    }
    for place, text in changes.items():
        parts = place.split("__")
        target = content[parts[0]][parts[1]]
        if parts[1] == "choices":
            target[parts[2]][parts[3]] = text
        else:
            target[parts[2]] = text

    return content


def set_of(content: Mapping, path: str = "set.yaml") -> QuestionSetFile:
    """A question set file's content as the access layer hands it over, without the library."""

    sections = {}
    for name in SECTIONS:
        section = content[name]
        sections[name] = SectionTexts(
            overall_question=section["overall"]["question"],
            overall_choice=section["overall"].get("choice"),
            leaves=tuple(section["leaves"]),
            questions=dict(section["questions"]),
            choices={
                question: dict(classes)
                for question, classes in section["choices"].items()
            },
        )

    return QuestionSetFile(
        path=Path(path),
        sha256=SHA,
        sections=sections,
    )


def set_text(
    *,
    leaves: Sequence[str] = LEAVES,
    overall: tuple[str, str] = OVERALL_CHOICE,
    **changes: str,
) -> str:
    """A question set's file text: its content as YAML with the keys in their own order, so it loads to the same shape."""

    return yaml.safe_dump(
        question_set(leaves=leaves, overall=overall, **changes),
        sort_keys=False,
    )


def candidate_file(
    name: str,
    *,
    sha: str | None = None,
    folder: Path | None = None,
    leaves: Sequence[str] = LEAVES,
) -> CandidateFile:
    """A question set file as the log names one, its sha256 that of a real set's text unless given.

    The set has the leaves given, its name in a trailing comment so two names never hash alike; under `folder` the text is
    written, so every reader of the baseline reads a set whose bytes hash as the log says.
    """

    text = set_text(leaves=leaves) + f"# {name}\n"
    path = f"sets/{name}{QUESTION_SET_SUFFIX}"
    if folder is not None:
        target = folder / "sets" / f"{name}{QUESTION_SET_SUFFIX}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        path = str(target)

    return CandidateFile(
        name=name,
        path=path,
        sha256=sha or hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def view_score_stub(ap_overall: float | None) -> ViewScore:
    """The find call's score with its figures alone."""

    return ViewScore(
        view=FIND,
        runs=1,
        ap_overall=ap_overall,
        measured_leaves=[],
        ap_leaves=None,
        ap_comb=ap_overall,
        brier=None,
        leaves=[],
    )


def section_score_stub(ap_comb: float | None, len_excess: float = 0.0) -> SectionScore:
    """A section score with its AP_comb on the find call, its characters those the length excess gives over Round 0's 1000."""

    return SectionScore(
        section=FIND,
        units=48,
        units_sha256=SHA,
        positives=12,
        views=[view_score_stub(ap_comb)],
        ap_comb=ap_comb,
        chars=round(1000 * (1 + len_excess)),
        chars_round0=1000,
        len_excess=len_excess,
    )


def stub_runs(folder: Path | None, split: str, root: str) -> dict[str, list[RunFile]]:
    """One stub run of the find call on a split, its two files by path and sha256.

    Under `folder` the files are written, holding their names, so the hashes are the files'.
    Without one, the files' paths under `root` carry a placeholder hash, so the loop lists a
    run on every split as the contract requires.
    """

    if folder is None:
        return {
            view: [
                RunFile(
                    records=FileRecord(
                        path=f"{root}/runs/{split}/{view}/records.jsonl",
                        sha256="0" * 64,
                    ),
                    counts=FileRecord(
                        path=f"{root}/runs/{split}/{view}/counts.json",
                        sha256="0" * 64,
                    ),
                )
            ]
            for view in VIEWS
        }

    runs = {}
    for view in VIEWS:
        target = folder / "runs" / split / view
        target.mkdir(parents=True, exist_ok=True)
        records = target / "records.jsonl"
        counts = target / "counts.json"
        records.write_text(f"{split} {view} records\n", encoding="utf-8")
        counts.write_text(f"{split} {view} counts\n", encoding="utf-8")
        runs[view] = [
            RunFile(
                records=FileRecord(path=str(records), sha256=sha256_of(records)),
                counts=FileRecord(path=str(counts), sha256=sha256_of(counts)),
            )
        ]

    return runs


def tune_entry_stub(
    name: str,
    *,
    score: float,
    loop: Loop | None = None,
    folder: Path | None = None,
    validation: FileRecord | None = None,
    kl: float = 0.0,
) -> TuneEntry:
    """A Tune entry reading the given Tune_score under the given KL penalty, so its AP_comb is the score plus the penalty's term; its runs the loop's Tune runs when a loop is given, admitted by the validation given, none for an incumbent."""

    ap_comb = score + LAMBDA_KL * kl

    return TuneEntry(
        candidate=candidate_file(name, folder=folder),
        validation=validation,
        validated=validation is not None,
        runs={stratum: dict(loop.runs[stratum]) if loop else {} for stratum in STRATA},
        shadow_runs=None,
        tune=TuneScore(
            section=FIND,
            strata={
                "random": section_score_stub(ap_comb),
                "keyword": section_score_stub(ap_comb),
            },
            kl=KlPenalty(
                by_view={FIND: dict.fromkeys(STRATA, kl)},
                by_stratum=dict.fromkeys(STRATA, kl),
                value=kl,
            ),
            score=score,
        ),
    )


def selection_stub(
    incumbent: TuneEntry,
    candidates: Sequence[TuneEntry],
    number: int = 1,
    loop_id: str = LOOP_ID,
) -> Selection:
    """A selection picking the best candidate, the first on a tie."""

    picked = max(candidates, key=lambda entry: entry.tune.score)

    return Selection(
        loop=loop_id,
        round=number,
        written_at="2026-01-01T00:00:00+00:00",
        section=FIND,
        incumbent=incumbent,
        candidates=list(candidates),
        picked=picked.candidate,
        advances=picked.tune.score > incumbent.tune.score,
    )


def val_score_stub(score: float) -> ValScore:
    """A Val score with its figure alone."""

    return ValScore(section=FIND, val=section_score_stub(score), score=score)


def reading_stub(
    accepted: bool,
    resamples: int = 10,
    seed: int = 1,
    incumbent_score: float = INCUMBENT_SCORE,
) -> GateReading:
    """A gate reading consistent with its own checks under Round 0's zero spreads: an accepted one a step over the incumbent's score with every replicate above zero, a rejected one a step under it with none, the baseline at Round 0's 0.6."""

    candidate_score = incumbent_score + STEP if accepted else incumbent_score - STEP

    return GateReading(
        candidate_val=val_score_stub(candidate_score),
        incumbent_val=val_score_stub(incumbent_score),
        baseline_val=val_score_stub(INCUMBENT_SCORE),
        delta=candidate_score - incumbent_score,
        section_run_spread=0.0,
        delta_floor=0.01,
        clears_delta=accepted,
        bootstrap=Bootstrap(
            resamples=resamples,
            seed=seed,
            sessions=8,
            retaken=0,
            probability_positive=1.0 if accepted else 0.0,
            mean_delta=0.1,
            low=0.0,
            high=0.2,
        ),
        accept_probability=ACCEPT_PROBABILITY,
        clears_bootstrap=accepted,
        verdict="accepted" if accepted else "rejected",
    )


def split_record(
    name: str,
    truth: Mapping[str, np.ndarray],
    sha: str = SHA,
    sessions: Sequence[str] = SESSIONS,
    folder: Path | None = None,
) -> SplitRecord:
    """A split record off synthetic truths, its measured leaves those of the truth's leaves with three positives or more; under `folder` a units file is written, holding the split's name, so the sha256 is the file's."""

    units = f"units/{name}-units.jsonl"
    if folder is not None:
        target = folder / "units" / f"{name}-units.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"{name}\n", encoding="utf-8")
        units = str(target)
        sha = sha256_of(target)

    return SplitRecord(
        name=name,
        units=units,
        units_sha256=sha,
        count=int(truth[OVERALL].size),
        sessions=len(set(sessions)),
        sessions_sha256=sha256_of_text("\n".join(sorted(set(sessions)))),
        positives=int(truth[OVERALL].sum()),
        measured_leaves={
            section: [leaf for leaf in leaves_of(truth) if int(truth[leaf].sum()) >= 3]
            for section in SECTIONS
        },
    )


def sealed_stub(folder: Path | None = None) -> SealedSplit:
    """The sealed split's identity over invented sessions; under `folder` a units file is written so the sha256 is the file's."""

    sha = SHA
    units = "units/sealed-units.jsonl"
    if folder is not None:
        target = folder / "units" / "sealed-units.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("sealed\n", encoding="utf-8")
        units = str(target)
        sha = sha256_of(target)

    sessions = [uuid_of(f"sealed-{session}") for session in SESSIONS]

    return SealedSplit(
        units=units,
        units_sha256=sha,
        sessions=len(sessions),
        sessions_sha256=sha256_of_text("\n".join(sorted(sessions))),
    )


def pins_stub() -> TemplatePins:
    """The shipped templates pinned as they are."""

    return TemplatePins(
        pinned_at="2026-01-01T00:00:00+00:00",
        templates={
            name: FileRecord(
                path=str(SHIPPED_TEMPLATES / f"{name}.md"),
                sha256=sha256_of(SHIPPED_TEMPLATES / f"{name}.md"),
            )
            for name in ("proposer", "trimmer", "merger")
        },
    )


def locks_stub(folder: Path | None, root: str) -> FileRecord:
    """The loop's locks record by path and sha256: under `folder` a stub file is written, so the hash is the file's; without one, a placeholder hash."""

    if folder is None:
        return FileRecord(path=f"{root}/locks.json", sha256="0" * 64)

    path = folder / "locks.json"
    if not path.exists():
        path.write_text("stub locks\n", encoding="utf-8")

    return FileRecord(path=str(path), sha256=sha256_of(path))


def loop_stub(
    truth: Mapping[str, np.ndarray],
    reading_runs: Mapping[str, int] | None = None,
    chars: Mapping[str, int] | None = None,
    root: str = "/loop-root",
    resamples: int = 10,
    seed: int = 1,
    folder: Path | None = None,
) -> Loop:
    """A loop record with the given reading runs and characters, every scored split off one synthetic truth, the vocabulary the truth's leaves under the hand-written set's overall, the shipped templates pinned, its id its own identity, its root absolute.

    Under `folder` the baseline set, the locks record, the units files and one run file per split
    are written, so their hashes are real and every path that reads the baseline reads a set.
    """

    runs = dict(reading_runs or {FIND: 1})
    root = str(folder.resolve()) if folder is not None else root
    leaves = leaves_of(truth)

    return with_identity(
        Loop(
            id="0" * 64,
            created_at="2026-01-01T00:00:00+00:00",
            root=root,
            seed=seed,
            resamples=resamples,
            baseline=candidate_file("baseline", folder=folder, leaves=leaves),
            vocabulary=vocabulary_of(set_of(question_set(leaves=leaves))),
            pins=pins_stub(),
            splits={
                name: split_record(name, truth, folder=folder) for name in SCORED_SPLITS
            },
            sealed=sealed_stub(folder),
            reading_runs=runs,
            chars=dict(chars or {FIND: 1000}),
            runs={name: stub_runs(folder, name, root) for name in SCORED_SPLITS},
            round0=FileRecord(path=f"{root}/round0.json", sha256="0" * 64),
            locks=locks_stub(folder, root),
            rounds_path=f"{root}/rounds.jsonl",
            lock_path=f"{root}/lock.json",
            replay_path=f"{root}/replay.json",
        )
    )


def round0_stub(
    view_spread: float = 0.0,
    section_spread: float = 0.0,
    reading_runs: Mapping[str, int] | None = None,
) -> Round0:
    """A Round 0 record with the given spreads, the baseline's scores stubbed at 0.5 on Tune and 0.6 on Val, the stub verdicts' incumbent score; the find call lists 2 runs at one reading run and 3 at two."""

    runs = dict(reading_runs or {FIND: 1})
    listed = 2 if runs[FIND] == 1 else 3

    return Round0(
        written_at="2026-01-01T00:00:00+00:00",
        views={
            FIND: ViewNoise(
                view=FIND,
                runs=listed,
                ap_overall_per_run=[0.5] * listed,
                single_run_spread=0.0,
                reading_runs=runs[FIND],
                spread=view_spread,
            )
        },
        sections={
            FIND: SectionNoise(
                section=FIND, varied=[], pairings=[], spread=section_spread
            )
        },
        tune={FIND: tune_entry_stub("baseline", score=0.5).tune},
        val={FIND: val_score_stub(INCUMBENT_SCORE)},
    )


def bundle_stub(loop: Loop, number: int) -> dict[str, FileRecord]:
    """The round's canonical bundle record, listing its error table by hash, and that table as a stub file, both under the loop's root and written once, each by path and sha256."""

    folder = bundle_dir(loop, number)
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / ERROR_TABLE_FILE
    if not table.exists():
        table.write_text(f"stub error table of round {number}\n", encoding="utf-8")
    bundle = folder / BUNDLE_FILE
    if not bundle.exists():
        bundle.write_text(
            Bundle(
                loop=loop.id,
                written_at="2026-01-01T00:00:00+00:00",
                round=number,
                pins=loop.pins,
                threshold=0.5,
                history={FIND: []},
                incumbents={FIND: loop.baseline},
                files=[
                    *(
                        FileRecord(path=f"{FIND}/{name}.md", sha256=SHA)
                        for name in ("proposer", "trimmer", "merger")
                    ),
                    FileRecord(path=ERROR_TABLE_FILE, sha256=sha256_of(table)),
                ],
            ).model_dump_json(indent=2)
            + "\n",
            encoding="utf-8",
        )

    return {
        "bundle": FileRecord(path=str(bundle), sha256=sha256_of(bundle)),
        "error_table": FileRecord(path=str(table), sha256=sha256_of(table)),
    }


def check_stub(name: CheckName, holds: bool) -> Check:
    """A check by its name and its bit: no problem when it holds, the tag check's one fault when it fails, the two shapes the contract admits."""

    problems = [] if holds else [Problem(fault="no tags")]

    return Check(name=name, holds=holds, problems=problems)


def validation_stub(
    loop: Loop,
    number: int,
    candidate: CandidateFile,
    baseline: CandidateFile,
    valid: bool = True,
) -> Validation:
    """A validation admitting a candidate for a round against the round's canonical bundle, its three checks holding, the tag check failing when it does not pass."""

    pinned = bundle_stub(loop, number)

    return Validation(
        loop=loop.id,
        round=number,
        section=FIND,
        written_at="2026-01-01T00:00:00+00:00",
        candidate=candidate,
        baseline=baseline,
        bundle=pinned["bundle"],
        error_table=pinned["error_table"],
        checks=[
            check_stub(name, valid or name != VALIDATION_CHECKS[-1])
            for name in VALIDATION_CHECKS
        ],
        valid=valid,
    )


def verdict_stub(
    candidate: CandidateFile,
    incumbent: CandidateFile,
    accepted: bool,
    admitted_by: tuple[FileRecord, FileRecord],
    loop: Loop,
    number: int = 1,
    held_to: tuple[float, FileRecord | None] = (INCUMBENT_SCORE, None),
) -> GateVerdict:
    """A gate verdict admitting a candidate under the loop, by the selection and validation files given as a pair.

    Its runs are the loop's Val runs, its scores a step from the incumbent's score it is held to,
    the incumbent's reading pinned in the record given with it, Round 0's without one.
    """

    selection, validation = admitted_by
    incumbent_score, pinned_in = held_to

    return GateVerdict(
        loop=loop.id,
        round=number,
        written_at="2026-01-01T00:00:00+00:00",
        section=FIND,
        candidate=candidate,
        incumbent=incumbent,
        baseline=loop.baseline,
        selection=selection,
        validation=validation,
        incumbent_pinned=pinned_in or loop.round0,
        baseline_pinned=loop.round0,
        candidate_runs=dict(loop.runs["val"]),
        incumbent_runs=dict(loop.runs["val"]),
        reading=reading_stub(
            accepted,
            resamples=loop.resamples,
            seed=loop.seed,
            incumbent_score=incumbent_score,
        ),
    )


def pinned(path: Path) -> FileRecord:
    """A file as pinned, by path and sha256."""

    return FileRecord(path=str(path), sha256=sha256_of(path))


def log_of(
    tmp_path: Path,
    script: Sequence[Play],
    loop: Loop | None = None,
    round0: Round0 | None = None,
) -> list[RoundRecord]:
    """A rounds log played out from a script under a stub loop rooted at tmp_path: per round, accepted, rejected or lost.

    Every validation, selection and verdict is written as the log requires; every candidate pays
    KL_STUB on Tune, and after an acceptance the incumbent is held to the candidate's score
    without that term, its Val reading pinned in the accepting verdict's file.
    """

    truth = truths_of(48)
    frame = loop or loop_stub(truth, folder=tmp_path)
    reading = round0 or round0_stub()
    tune_score = 0.5
    val_score = INCUMBENT_SCORE
    pinned_in = frame.round0
    rounds: list[RoundRecord] = []
    for number, play in enumerate(script, 1):
        incumbent = statuses_of(rounds, frame)[FIND].incumbent
        incumbent_entry = tune_entry_stub(incumbent.name, score=tune_score, loop=frame)
        name = f"c{number}"
        score = tune_score - STEP if play == "lost" else tune_score + STEP
        candidate = candidate_file(name, folder=tmp_path)
        validation = validation_stub(frame, number, candidate, incumbent)
        validation_path = tmp_path / f"validation-{number}.json"
        validation_path.write_text(
            validation.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        entry = tune_entry_stub(
            name,
            score=score,
            loop=frame,
            folder=tmp_path,
            validation=pinned(validation_path),
            kl=KL_STUB,
        )
        selection = selection_stub(incumbent_entry, [entry], number, frame.id)
        selection_path = tmp_path / f"selection-{number}.json"
        selection_path.write_text(
            selection.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        selections = {FIND: (selection, given(selection_path))}
        verdicts = {}
        if play != "lost":
            verdict = verdict_stub(
                candidate,
                incumbent,
                play == "accepted",
                (pinned(selection_path), pinned(validation_path)),
                frame,
                number,
                (val_score, pinned_in),
            )
            path = tmp_path / f"verdict-{number}.json"
            path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
            verdicts[FIND] = (verdict, given(path))
            if play == "accepted":
                tune_score = score + LAMBDA_KL * KL_STUB
                val_score += STEP
                pinned_in = pinned(path)

        rounds.append(round_of(rounds, frame, reading, selections, verdicts))

    return rounds


def write_question_set(
    path: Path,
    *,
    leaves: Sequence[str] = LEAVES,
    overall: tuple[str, str] = OVERALL_CHOICE,
    **changes: str,
) -> str:
    """The question set written at `path`, its text set_text's, under its own sha256, which is returned."""

    path.parent.mkdir(parents=True, exist_ok=True)
    content = set_text(leaves=leaves, overall=overall, **changes)
    path.write_text(content, encoding="utf-8")

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_units(
    path: Path,
    truth: Mapping[str, np.ndarray],
    sessions: Sequence[str],
    uuids: Sequence[str],
    overall: tuple[str, str] = OVERALL_CHOICE,
) -> None:
    """A units file off synthetic truths, every leaf a positive carries by the truth's names, a positive's class of the overall question the one that means pushback."""

    question, pushback = overall
    names = leaves_of(truth)
    lines = []
    for index, (session, uuid) in enumerate(zip(sessions, uuids, strict=True)):
        positive = bool(truth[OVERALL][index])
        leaves = [leaf for leaf in names if bool(truth[leaf][index])]
        if positive and not leaves:
            leaves = [names[0]]

        lines.append(
            json.dumps(
                {
                    "session": session,
                    "uuid": uuid,
                    "label": "positive" if positive else "negative",
                    "leaves": leaves if positive else [],
                    "choices": {question: pushback} if positive else {},
                }
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def call_of(answers: dict, *, tokens: int = 100, model: str = "example-model") -> dict:
    """One classify call in the record's shape, under the model named."""

    return {
        "requested_model": model,
        "model": f"{model}-1",
        "backend": "chat",
        "endpoint": "example",
        "input_tokens": tokens,
        "output_tokens": 2,
        "attempts": 1,
        "requests": 1,
        "answers": answers,
    }


def find_answers(
    probability: Mapping[str, float], overall: tuple[str, str] = OVERALL_CHOICE
) -> dict:
    """The find call's first-request answers off per-question probabilities, the overall question's pushback class at the overall, every other question of the probabilities a leaf."""

    question, pushback = overall
    reply = float(probability[OVERALL])
    rest = (1 - reply) / 2
    classes = {pushback: reply, "artifact": rest, "none": rest}

    return {
        question: {"choice": max(classes, key=classes.get), "probabilities": classes},
        **{leaf: float(probability[leaf]) for leaf in leaves_of(probability)},
        "fixed_after": {
            "choice": "n-a",
            "probabilities": {
                "yes": 0.1,
                "partial": 0.1,
                "ack": 0.1,
                "no": 0.1,
                "n-a": 0.6,
            },
        },
    }


# The code every hand-written audit record and run record names: one clean clone's tree id.
CODE_RECORD = {"kind": "tree", "id": "c0de" * 16}


def record_of(
    session: str,
    *,
    uuid: str,
    index: int,
    probabilities: Mapping[str, float],
    sha: str,
    model: str = "example-model",
    overall: tuple[str, str] = OVERALL_CHOICE,
) -> dict:
    """One audit record in the audit's shape with the find call's answers, under the model named."""

    return {
        "kind": "record",
        "session_id": session,
        "path": "example/sessions.jsonl",
        "log_sha256": "1" * 64,
        "turn_index": index + 1,
        "uuid": uuid,
        "timestamp": f"2026-01-03T09:{index % 60:02d}:00.000Z",
        "reply_tokens": 12,
        "tokenizer": "words",
        "reader_rule": READER_RULE,
        "log_format": "claude-code",
        "relay_patterns": {"source": "none"},
        "questions_sha256": sha,
        "prompts_sha256": PROMPTS_SHA,
        "reply_turns_back": 0,
        "blocks_before": 1,
        "blocks_after": 1,
        "after_closed": True,
        "after_hash": "0" * 64,
        "find": call_of(find_answers(probabilities, overall), tokens=100, model=model),
        "threshold": 0.5,
        "block_gate": 0.15,
        "positive": float(probabilities[OVERALL]) >= 0.5,
        "code": CODE_RECORD,
    }


def counts_of(
    sha: str,
    *,
    chars: Mapping[str, int],
    turns: int,
    units: Path,
    run: int = 1,
    leaves: Sequence[str] = LEAVES,
    overall: tuple[str, str] = OVERALL_CHOICE,
) -> dict:
    """A counts.json in the audit's shape with the run record the scoring reads.

    The measured leaves and the overall as the set declares them, the question texts'
    characters, and the units file the run covered; the run's number sets its wall time, so two
    runs differ in their bytes.
    """

    question, pushback = overall

    return {
        "sessions": len(SESSIONS),
        "turns": turns,
        "calls": turns,
        "input_tokens": 1100 * turns,
        "output_tokens": 6 * turns,
        "positives": 0,
        "leaves": dict.fromkeys(leaves, 0),
        "choices": {},
        "recall": None,
        "tokenizer": "words",
        "threshold": 0.5,
        "uncovered": [],
        "store": "<store>",
        "copies": [],
        "run": {
            "reader_rule": READER_RULE,
            "log_format": "claude-code",
            "relay_patterns": {"source": "none"},
            "parallel": 1,
            "parallel_cap": 3,
            "parallel_peak": 1,
            "parallel_end": 1,
            "classify_window": 1,
            "questions_sha256": sha,
            "prompts_sha256": PROMPTS_SHA,
            "question_texts": {"find": chars[FIND]},
            "measured": {
                "find": {
                    "overall": {"question": question, "choice": pushback},
                    "leaves": list(leaves),
                }
            },
            "block_gate": 0.15,
            "retries": 2,
            "backoff": 1.0,
            "backoff_cap": 60.0,
            "calls": turns,
            "attempts": turns,
            "seconds": 60.0 * run,
            "interrupted": False,
            "calls_per_minute": turns / run,
            "failed": [],
            "superseded": [],
            "refused": [],
            "holds": [],
            "units": {
                "sha256": sha256_of(units),
                "count": len(units.read_text(encoding="utf-8").split()),
            },
            "code": CODE_RECORD,
        },
    }


def write_audit(
    folder: Path,
    *,
    reading: Reading,
    sha: str,
    chars: Mapping[str, int],
    units: Path,
    skip: Sequence[int] = (),
    model: str = "example-model",
    overall: tuple[str, str] = OVERALL_CHOICE,
) -> Path:
    """A records.jsonl with its counts.json under `folder`, one record per unit of the reading but the skipped indices.

    The run was asked under the question set `asked` names by version and sha256, covers the
    units file at `units` under the model named, its leaves the reading's and its overall as
    given; a folder named run-N is the run numbered N, so two runs of one reading differ in their
    counts. The records file's path is returned.
    """

    number = folder.name.removeprefix("run-")
    run = int(number) if number.isdigit() else 1
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for index in range(reading.units):
        if index in skip:
            continue

        probabilities = {
            question: reading.probability[question][index]
            for question in reading.questions
        }
        lines.append(
            json.dumps(
                record_of(
                    reading.sessions[index],
                    uuid=reading.uuids[index],
                    index=index,
                    probabilities=probabilities,
                    sha=sha,
                    model=model,
                    overall=overall,
                )
            )
        )

    leaves = reading.questions[1:]
    (folder / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "counts.json").write_text(
        json.dumps(
            counts_of(
                sha,
                chars=chars,
                turns=len(lines),
                units=units,
                run=run,
                leaves=leaves,
                overall=overall,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return folder / "records.jsonl"


def write_runs(path: Path, units: Path, records: Sequence[Path]) -> Path:
    """A Runs record at `path` listing the find call's runs, its paths relative to the record's folder where they can be."""

    path.parent.mkdir(parents=True, exist_ok=True)
    base = path.parent

    def named(target: Path) -> str:
        return (
            str(target.relative_to(base))
            if target.is_relative_to(base)
            else str(target)
        )

    content = {
        "units": named(units),
        "records": {FIND: [named(record) for record in records]},
    }
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    return path

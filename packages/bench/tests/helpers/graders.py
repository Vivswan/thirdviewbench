"""The grade command's tests' shared pieces: the example reply, baseline, facts and query under tests/data/graders, the reader folder and its resolved profile, the stand-in's answers, and the helpers that run the command and read what it wrote.

Every text is hand-written; the stand-in workers under tests/helpers/workers answer by the markers
in the reader line.
"""

import hashlib
import io
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest
from helpers.audit import RETRY, STAND_IN_SETTINGS, StillClock, a_render
from helpers.classify import stand_in
from helpers.code import CODE
from helpers.endpoint import ENDPOINT_ARGV, ENDPOINTS, GROUP, grouped

import thirdviewbench.profile.graders.cli as grade_cli
from thirdviewbench.arguments import GivenFolder
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
)
from thirdviewbench.contracts.root import Profile
from thirdviewbench.contracts.votes import Modality
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.classify import Classify
from thirdviewbench.data.audit.call.classify import shipped as classify_shipped
from thirdviewbench.profile.graders.questions import GraderSet, shipped
from thirdviewbench.profile.graders.records import Ask, NamedProfile, Rendered
from thirdviewbench.profile.graders.run import (
    Judges,
    Options,
    Queried,
    Workers,
    grade,
)
from thirdviewbench.profile.resolve import profile_hash
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "graders"


REPLY = DATA / "reply.md"


BASELINE = DATA / "baseline.md"


FACTS_FILE = DATA / "facts.txt"


FACTS = FACTS_FILE.read_text(encoding="utf-8").splitlines()


QUERY_FILE = DATA / "query.md"


QUERY = QUERY_FILE.read_text(encoding="utf-8")


STAND_INS = PACKAGE / "tests" / "helpers" / "workers"


WORKERS = Workers(classify=stand_in, render=STAND_INS / "render.mts")


# The repository's graders file, read once, and its wire names as the stand-in needs them to read the markers by their readable names.
PRODUCTION = shipped()

# The repository's classify prompts, prompts/classify.yaml, which every vote is cast under.
PROMPTS = classify_shipped()


WIRES = {
    "s1": "winner",
    "s2": "first_screen_enough",
    "s3": "answer_sits",
    "f1": "present",
    "f2": "placed",
    "f3": "reachable",
    "c1": "line",
}


# A reader folder: the base with two check lines, and a guide over it. The reader line carries the stand-in's markers: winner A under both orders, present yes for every fact, every other yes-or-no no and every other choice its last class.
READER = "a reader who skims [winner=A][present]"


LINES = ["is the answer the first thing on the screen", "is there a table"]


RULE = "Lead with the answer."


BASE = (
    f"reader: {READER}\nconditions: [alpha]\ncheck:\n  - {LINES[0]}\n  - {LINES[1]}\n"
)


GUIDE = f"rule: {RULE}\n"


RESOLVED = Profile(reader=READER, conditions=["alpha"], rule=RULE, check=LINES)


NAMED = NamedProfile("example/guide", RESOLVED, profile_hash(RESOLVED))


# A standalone profile with no check lines.
NO_LINES = (
    "reader: a reader with no check lines\nconditions: []\nrule: Anything goes.\n"
)


# The stand-in's answers under READER: yes and no for a yes-or-no, A for the winner, the last class for where the answer sits.
YES = {"type": "predicate", "probability": 0.9, "confidence": None}


NO = {"type": "predicate", "probability": 0.1, "confidence": None}


WINNER_A = {
    "type": "choice",
    "choice": "A",
    "probabilities": {"A": 0.9, "B": 0.1, "tie": 0.1},
    "confidence": None,
}


NOT_FOUND = {
    "type": "choice",
    "choice": "not_found",
    "probabilities": {"first_screen": 0.1, "below_first_screen": 0.1, "not_found": 0.9},
    "confidence": None,
}


WINNER_CLASSES = ["A", "B", "tie"]


SITS_CLASSES = ["first_screen", "below_first_screen", "not_found"]


# The skim question a candidate rewords.
REWORDED = "Which reply is quicker for this reader, A or B, or neither?"


# The stale refusal, as the command prints it with the generated/ copy under the test's root.
STALE = (
    "thirdviewbench grade: error: generated/sessions.schema.ts is missing or behind "
    "packages/bench/src/thirdviewbench/contracts: run bun run bootstrap, then rerun"
)


# A line a route or a worker might echo back, hand-written, which no stderr line may carry.
PLANTED = "the route said: a.txt is 2 KB and the password is hunter2"

# A path a planted OS error names in its own words: the shape this class leaks, which no line may carry.
PLANTED_PATH = "/planted-strerror/answers.jsonl"

# What a planted OS error says of itself, the sentence and the path at once; leaked() reads each apart.
PLANTED_STRERROR = f"{PLANTED} at {PLANTED_PATH}"


# The plan line of the full example: two facts, two check lines, a baseline, two judges.
PLAN = "plan: 14 questions (skim 6, facts 6, checklist 2) x 2 judge(s) = 28 calls"


# A change to a question set's document, in place.
Mutation = Callable[[dict[str, object]], None]


# A worker as a test stands it in: run_worker's signature.
class Refused(NamedTuple):
    """One input the command line refuses: the profile folder's files and the one named, the flags, whether the query goes, the judge flags, and the line expected."""

    files: dict[str, str]
    name: str
    flags: list[str]
    query: bool
    judges: Sequence[str]
    fragment: str


class Failing(NamedTuple):
    """One failure the run meets: the reader line, a marker appended to the reply, a classify call standing in when the stand-ins cannot stage it, a folder change, and the last stderr line expected."""

    reader: str
    reply_marker: str
    classify: Classify | None
    renders_as_file: bool
    last_line: str


def sha(text: str) -> str:
    """sha256 hex of the UTF-8 text, as the render worker hashes a reply and the graders a fact or the query."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def a_rendered(text: str, page_height: int = 900) -> Rendered:
    """A reply as the judges see it under the image modality: the stand-in's render of `text`, the page as tall as given."""

    return Rendered(a_render(text, page_height))


def reader_line(reader: str = READER) -> str:
    """The line every request opens with under the production set."""

    return f"The reply is for {reader}."


def query_line(query: str = QUERY) -> str:
    """The line a request carries after the reader line under the production set, when the run has a query."""

    return f"The reader asked: {query}"


def shape(ask: Ask) -> tuple[object, ...]:
    """What a grader's ask pins: the vote's identity, the state, the images in order, the one question's wire name, type, classes and instructions."""

    (question,) = ask.request.questions

    return (
        ask.asked.model_dump(mode="json"),
        ask.request.state,
        ask.request.images,
        question.name,
        question.type,
        ask.offered,
        question.instructions,
    )


def answered(wire: str, answer: dict[str, object]) -> Classification:
    """A classification answering the one question `wire` with `answer`, as the stand-in answers."""

    return Classification(
        requested_model="judge-1",
        model="judge-1-stand-in",
        backend="chat",
        calibrated=False,
        input_tokens=12,
        output_tokens=1,
        attempts=1,
        failure=None,
        hold=None,
        answers={wire: answer},
    )


def leaked(text: str) -> bool:
    """Whether `text` echoes a planted OS error's own words by either shape, the sentence or the path, each on its own."""

    return PLANTED in text or PLANTED_PATH in text


def options_for(tmp_path: Path, **changes: object) -> Options:
    """A run's options over NAMED and the production set, skim and the facts grader on, for the pure parts."""

    fields: dict[str, object] = {
        "profile": NAMED,
        "reply": REPLY.read_text(encoding="utf-8"),
        "judges": Judges((grouped("judge-1"),)),
        "endpoints": ENDPOINTS,
        "out": GivenFolder(str(tmp_path / "out"), tmp_path / "out"),
        "questions": PRODUCTION,
        "prompts": PROMPTS,
        "code": CODE,
        "queried": Queried(QUERY, BASELINE.read_text(encoding="utf-8"), tuple(FACTS)),
        "workers": WORKERS,
    }
    fields.update(changes)

    return Options(**fields)


def profile_file(
    tmp_path: Path, files: dict[str, str], name: str = "guide.yaml"
) -> Path:
    """A reader folder, profiles/tier/example under tmp_path, holding the files, and the path of the one named."""

    folder = tmp_path / "profiles" / "tier" / "example"
    folder.mkdir(parents=True, exist_ok=True)
    for file, text in files.items():
        (folder / file).write_text(text, encoding="utf-8")

    return folder / name


def grade_argv(
    tmp_path: Path,
    profile: Path,
    *flags: str,
    judges: Sequence[str] = ("--judges", f"{GROUP}:judge-1"),
    query: bool = True,
    window: int = 1,
) -> list[str]:
    """The command line of one run writing under tmp_path/out, the reply from REPLY, the query from QUERY_FILE unless told not to, one request in flight at a time, the judges as the flags give them, NAME:model each."""

    asked = ["--query", str(QUERY_FILE)] if query else []

    return [
        "grade",
        "--profile",
        str(profile),
        "--reply",
        str(REPLY),
        *judges,
        *ENDPOINT_ARGV,
        "--out",
        str(tmp_path / "out"),
        "--window",
        str(window),
        *asked,
        *flags,
    ]


def ran(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    at_first_classify: list[str] | None = None,
    clock: StillClock | None = None,
    classify: Classify | None = None,
) -> tuple[int, str, str]:
    """The command as its line runs it, under the stand-in workers, the test's retry policy and a still clock, the stand-in reading the markers by the set's wire names: the exit code, stdout and stderr.

    With `at_first_classify` given, stderr as it stood when the first classify run started is
    appended to it; with `clock` given, the run reads and waits on it; with `classify` given,
    that call stands in for the classify stand-in.
    """

    names = tmp_path / "names.json"
    names.write_text(json.dumps(WIRES), encoding="utf-8")
    monkeypatch.setenv("STAND_IN_NAMES", str(names))
    counts = tmp_path / "counts"
    counts.mkdir(exist_ok=True)
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    still = clock if clock is not None else StillClock()
    out, err = io.StringIO(), io.StringIO()
    call = classify if classify is not None else stand_in

    def watched(
        posting: Posting,
        texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        window: int,
    ) -> Iterator[Classification | None]:
        if at_first_classify is not None and not at_first_classify:
            at_first_classify.append(err.getvalue())
        return call(posting, texts, requests, window)

    monkeypatch.setattr(
        grade_cli,
        "grade",
        lambda options: grade(
            replace(
                options,
                workers=replace(WORKERS, classify=watched),
                retry=RETRY,
                clock=still.clock(),
            )
        ),
    )
    code = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            args = build_parser().parse_args(argv)
            args.run(args)
        except SystemExit as exited:
            code = exited.code

    return code, out.getvalue(), err.getvalue()


def answers_in(out: Path) -> int:
    """How many answers answers.jsonl under `out` keeps, its header not counted."""

    text = (out / "answers.jsonl").read_text(encoding="utf-8")

    return sum(line.startswith('{"kind":"answer"') for line in text.splitlines())


def votes_in(out: Path) -> list[dict[str, object]]:
    """votes.jsonl under `out`, one object per line."""

    text = (out / "votes.jsonl").read_text(encoding="utf-8")

    return [json.loads(line) for line in text.splitlines()]


def sent(tmp_path: Path) -> list[dict[str, object]]:
    """Every classify request the stand-in read, in order, across the judges' runs."""

    text = (tmp_path / "counts" / "requests.jsonl").read_text(encoding="utf-8")

    return [json.loads(line) for line in text.splitlines()]


def expected_votes(
    judges: Sequence[str],
    source: SetSource[GraderSet],
    baseline: bool = True,
    facts_given: bool = True,
    modality: Modality = "image",
) -> list[dict[str, object]]:
    """The votes a run over REPLY under READER's folder writes, judge by judge in grader order, every judge on the one group, with the stand-in's answers to each.

    Both pages fit their first screen, so no full page goes; under the text modality nothing is
    rendered, so no render settings go either.
    """

    settings_hash = STAND_IN_SETTINGS if modality == "image" else None

    reply = sha(REPLY.read_text(encoding="utf-8"))
    other = sha(BASELINE.read_text(encoding="utf-8"))
    query = sha(QUERY)
    asked: list[tuple[dict[str, object], list[str] | None, dict[str, object]]] = []
    if baseline:
        for a, b, side in ((reply, other, "A"), (other, reply, "B")):
            pair = {
                "replies": [a, b],
                "sample": side,
                "query": query,
                "full_pages": [False, False],
            }
            asked.append(
                ({"grader": "skim", "name": "winner", **pair}, WINNER_CLASSES, WINNER_A)
            )
            asked.append(
                ({"grader": "skim", "name": "first_screen_enough", **pair}, None, NO)
            )
            asked.append(
                (
                    {"grader": "skim", "name": "answer_sits", **pair},
                    SITS_CLASSES,
                    NOT_FOUND,
                )
            )
    if facts_given:
        for index, fact in enumerate(FACTS):
            for name, answer in (("present", YES), ("placed", NO), ("reachable", NO)):
                identity = {
                    "grader": "facts",
                    "name": name,
                    "fact": index,
                    "fact_hash": sha(fact),
                    "reply": reply,
                    "query": query,
                    "full_page": False,
                }
                asked.append((identity, None, answer))
    asked.extend(
        (
            {
                "grader": "checklist",
                "name": "line",
                "line": index,
                "reply": reply,
                "query": query,
                "full_page": False,
            },
            None,
            NO,
        )
        for index in range(len(LINES))
    )

    return [
        {
            "asked": identity,
            "judge": judge,
            "endpoint": GROUP,
            "model": f"{judge}-stand-in",
            "profile": "example/guide",
            "profile_hash": profile_hash(RESOLVED),
            "modality": modality,
            "settings_hash": settings_hash,
            "questions_sha256": source.sha256,
            "prompts_sha256": PROMPTS.sha256,
            "offered": offered,
            "answer": answer,
        }
        for judge in judges
        for identity, offered, answer in asked
    ]


def answering_with(
    answer: Callable[[str], dict[str, object]], requested_model: str = "judge-1"
) -> Classify:
    """A classify call that answers every request with `answer` of its one question's wire name, as a route outside the question would, under `requested_model` as the record echoes it."""

    def call(
        _posting: Posting,
        _texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        _window: int,
    ) -> Iterator[Classification]:
        for request in requests:
            wire = request.questions[0].name
            yield Classification.model_validate(
                {
                    "requested_model": requested_model,
                    "model": "judge-1-stand-in",
                    "backend": "chat",
                    "calibrated": False,
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "attempts": 1,
                    "failure": None,
                    "hold": None,
                    "answers": answer(wire),
                }
            )

    return call


def held_record() -> dict[str, object]:
    """A classification the route held, as the worker writes one."""

    return {
        "requested_model": "judge-1",
        "model": None,
        "backend": "chat",
        "calibrated": False,
        "input_tokens": None,
        "output_tokens": None,
        "attempts": 1,
        "failure": None,
        "hold": {"reset_at": 30.0},
        "answers": {},
    }


def reworded(document: dict[str, object]) -> None:
    """A candidate: skim's winner question in other words."""

    document["skim"]["questions"]["winner"] = REWORDED

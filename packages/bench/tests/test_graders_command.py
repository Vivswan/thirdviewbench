"""thirdviewbench grade over hand-written replies through the stand-in render and classify workers: what the command publishes, says and refuses.

Pinned: one vote per question, judge and order under the repository file's sha256,
the renders and the store left beside the votes and no part file; the paid-call line on stderr
before the first classify call; the query riding with every grader when given and the checklist
asking without it otherwise, its text on no line; the graders selected by the inputs given; the
profile named from its path as typed, a linked folder's physical name on no vote; a questions file asked in its words with its
hash on every vote, refused through the shared loader as the audit's is; every usage
refusal at the command line before any worker; the stale generated/ refusal; a worker or judge
failure as exit 1 with nothing published and no worker's or route's words printed; the part file
gone when the publish itself fails; an --out the votes cannot land in refused before any paid
call; a worker outside the run's protocol as a failure named by kind; and a worker that cannot
start named with the kind, never by its temp file's path, under --out or elsewhere.
"""

import errno
import hashlib
import re
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE, question_document, question_file
from helpers.contracts import place_among
from helpers.endpoint import ENDPOINTS, GROUP
from helpers.graders import (
    BASE,
    BASELINE,
    FACTS_FILE,
    GUIDE,
    LINES,
    NO,
    NO_LINES,
    PLAN,
    PLANTED,
    PLANTED_STRERROR,
    PRODUCTION,
    QUERY,
    READER,
    REPLY,
    REWORDED,
    STALE,
    WORKERS,
    Failing,
    Mutation,
    Refused,
    a_rendered,
    answered,
    answering_with,
    answers_in,
    expected_votes,
    grade_argv,
    held_record,
    leaked,
    options_for,
    profile_file,
    query_line,
    ran,
    reworded,
    sent,
    votes_in,
)

import thirdviewbench.workers as workers_module
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
)
from thirdviewbench.contracts.questions import QuestionSet
from thirdviewbench.contracts.refusal import SetContract
from thirdviewbench.data.audit.chat import Posting
from thirdviewbench.data.audit.classify import Classify
from thirdviewbench.profile.graders import checklist
from thirdviewbench.profile.graders.questions import GraderSet
from thirdviewbench.profile.graders.run import (
    NOTHING_TO_GRADE,
    GradeError,
)
from thirdviewbench.readers import question_sets
from thirdviewbench.workers import GENERATED, PACKAGE

# A judge the worker answers under that the command never asked for: a model id in shape, which no line may carry.
OTHER_JUDGE = "planted-other-judge"


def test_grade_publishes_one_vote_per_question_judge_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every answer is one line of votes.jsonl, judge by judge in grader order, under the sha256 of the repository file's bytes, so a reworded set can never be mistaken for it; the renders sit under renders/ and no part file stays behind."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(
        tmp_path,
        profile,
        "--baseline",
        str(BASELINE),
        "--facts",
        str(FACTS_FILE),
        judges=("--judges", "example:judge-1", "example:judge-2"),
    )

    code, out, _ = ran(argv, tmp_path, monkeypatch)

    assert (code, out, votes_in(tmp_path / "out")) == (
        0,
        f"28 vote(s) in {tmp_path / 'out' / 'votes.jsonl'}\n",
        expected_votes(["judge-1", "judge-2"], PRODUCTION),
    )


def test_a_published_run_leaves_the_renders_and_the_store_and_no_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a publish the folder holds what a reader and a rerun need and nothing half-done: the renders under renders/, the store with every answer as the receipt, and no votes.jsonl.part."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, _ = ran(
        grade_argv(tmp_path, profile, "--baseline", str(BASELINE)),
        tmp_path,
        monkeypatch,
    )

    out = tmp_path / "out"
    assert (
        code,
        (out / "renders").is_dir(),
        answers_in(out),
        (out / "votes.jsonl.part").exists(),
    ) == (
        0,
        True,
        8,
        False,
    )


def test_the_plan_line_is_said_before_the_first_classify_call_and_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's paid calls are questions times judges times orders, said as one line before the first classify call and not after: stderr holds the line when the first classify worker starts, and nothing more at the end."""

    at_first_classify: list[str] = []
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(
        tmp_path,
        profile,
        "--baseline",
        str(BASELINE),
        "--facts",
        str(FACTS_FILE),
        judges=("--judges", "example:judge-1", "example:judge-2"),
    )

    code, _, err = ran(argv, tmp_path, monkeypatch, at_first_classify)

    assert (code, at_first_classify, err) == (0, [PLAN + "\n"], PLAN + "\n")


@pytest.mark.parametrize(
    ("flags", "query", "queries"),
    [
        (
            ["--baseline", str(BASELINE), "--facts", str(FACTS_FILE)],
            True,
            [query_line()] * 14,
        ),
        ([], True, [query_line()] * 2),
        ([], False, [None] * 2),
    ],
    ids=[
        "every grader with the query",
        "the checklist alone with the query",
        "the checklist alone without it",
    ],
)
def test_the_query_rides_with_every_grader_when_given_and_the_checklist_asks_without_it_otherwise(
    flags: list[str],
    query: bool,
    queries: list[str | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check line that refers to the question is answerable only with the query, so the checklist's requests carry the query line as skim's and the facts grader's do when --query is given, and none without it.

    The one judge's requests as the stand-in read them; the query's text reaches no line the
    command prints. The checklist once asked without the query whatever was given, and --query
    alone was refused as taken by nothing.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, *flags, query=query)

    code, out, err = ran(argv, tmp_path, monkeypatch)

    carried = [request["state"].get("query") for request in sent(tmp_path)]
    assert (code, carried, QUERY.strip() in out + err) == (0, queries, False)


@pytest.mark.parametrize(
    ("files", "name", "flags", "graders", "line"),
    [
        (
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            [],
            ["checklist"] * 2,
            "plan: 2 questions (checklist 2) x 1 judge(s) = 2 calls",
        ),
        (
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", str(BASELINE)],
            ["skim"] * 6 + ["checklist"] * 2,
            "plan: 8 questions (skim 6, checklist 2) x 1 judge(s) = 8 calls",
        ),
        (
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--facts", str(FACTS_FILE)],
            ["facts"] * 6 + ["checklist"] * 2,
            "plan: 8 questions (facts 6, checklist 2) x 1 judge(s) = 8 calls",
        ),
        (
            {"plain.yaml": NO_LINES},
            "plain.yaml",
            ["--baseline", str(BASELINE)],
            ["skim"] * 6,
            "plan: 6 questions (skim 6) x 1 judge(s) = 6 calls",
        ),
    ],
    ids=[
        "check lines alone run the checklist",
        "a baseline adds skim",
        "facts add the facts grader",
        "no check lines and a baseline run skim alone",
    ],
)
def test_the_graders_run_are_the_inputs_given(
    files: dict[str, str],
    name: str,
    flags: list[str],
    graders: list[str],
    line: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grader with no input to work on is not run and not counted: skim needs the baseline, the facts grader the facts, the checklist a profile with check lines, and the plan line says exactly what runs."""

    profile = profile_file(tmp_path, files, name)
    query = any(flag in flags for flag in ("--baseline", "--facts"))

    code, _, err = ran(
        grade_argv(tmp_path, profile, *flags, query=query), tmp_path, monkeypatch
    )

    votes = votes_in(tmp_path / "out")
    assert (code, err.splitlines(), [vote["asked"]["grader"] for vote in votes]) == (
        0,
        [line],
        graders,
    )


@pytest.mark.parametrize(
    ("cwd", "given", "name"),
    [
        ("profiles/tier/alias", "guide.yaml", "guide"),
        (".", "profiles/tier/alias/guide.yaml", "alias/guide"),
    ],
    ids=["a bare name from inside the link", "the link's path as typed"],
)
def test_the_profile_is_named_as_typed_from_a_linked_working_directory(
    cwd: str, given: str, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare `guide.yaml` from inside a link to a reader folder names the profile by its stem alone on every vote, and `profiles/tier/alias/guide.yaml` names it alias/guide, as profile check names the file: the name is read from the argument as typed.

    The physical folder's name reaches no line printed, no vote and nothing kept. The name once
    came from the absolute path, which the working directory supplies in its physical spelling,
    so a bare name from inside a link named the physical folder on every vote.
    """

    physical = tmp_path / "profiles" / "tier" / "physical"
    physical.mkdir(parents=True)
    (physical / "base.yaml").write_text(BASE, encoding="utf-8")
    (physical / "guide.yaml").write_text(GUIDE, encoding="utf-8")
    (physical.parent / "alias").symlink_to(physical, target_is_directory=True)
    monkeypatch.chdir(tmp_path / cwd)
    argv = grade_argv(tmp_path, Path(given), query=False)

    code, out, err = ran(argv, tmp_path, monkeypatch)

    folder = tmp_path / "out"
    written = [
        out,
        err,
        (folder / "answers.jsonl").read_text(encoding="utf-8"),
        (folder / "votes.jsonl").read_text(encoding="utf-8"),
    ]
    assert (code, {vote["profile"] for vote in votes_in(folder)}) == (0, {name})
    assert ["physical" in text for text in written] == [False] * 4


def misnamed(document: dict[str, object]) -> None:
    """A candidate whose skim section asks a question under a key that is no name."""

    reworded(document)
    document["skim"]["questions"]["win ner"] = document["skim"]["questions"].pop(
        "winner"
    )
    document["skim"]["choices"]["win ner"] = document["skim"]["choices"].pop("winner")


def binary_reader(document: dict[str, object]) -> None:
    """A candidate whose reader line is a !!binary scalar, which lax validation would decode into a text the file never shows."""

    reworded(document)
    document["template"]["reader"] = b"The reply is for {reader}."


def stray_key(document: dict[str, object]) -> None:
    """A candidate with a fifth key under template, which the shape does not declare."""

    reworded(document)
    document["template"]["aside"] = "never read"


def top_stray_key(document: dict[str, object]) -> None:
    """A candidate with a fifth top-level key, which the set's own shape does not declare."""

    reworded(document)
    document["aside"] = "never read"


def overall_as_choice(document: dict[str, object]) -> None:
    """A candidate whose skim choice is named pushback, the audit's reserved name for the overall, which the graders' set does not reserve."""

    reworded(document)
    document["skim"]["questions"]["pushback"] = document["skim"]["questions"].pop(
        "winner"
    )
    document["skim"]["choices"]["pushback"] = document["skim"]["choices"].pop("winner")


# The shipped graders' set as a document, for the places the refusal cases name.
GRADERS = question_document(PRODUCTION.path)


@pytest.mark.parametrize(
    ("mutation", "model", "fragment"),
    [
        (binary_reader, GraderSet, "template.reader: Input should be a valid string"),
        (
            stray_key,
            GraderSet,
            f"template: {place_among(GRADERS['template'], 'aside')}: Extra inputs are not permitted",
        ),
        (
            top_stray_key,
            GraderSet,
            f"{place_among(GRADERS, 'aside')}: Extra inputs are not permitted",
        ),
        (None, GraderSet, "template: Field required"),
        (reworded, QuestionSet, "find: Field required"),
    ],
    ids=[
        "strict: a binary scalar where a text goes",
        "a stray key, by its place and never its text",
        "a stray top-level key, by its place and never its text",
        "the audit's set read as the graders'",
        "the graders' set read as the audit's",
    ],
)
def test_the_graders_set_is_refused_through_the_shared_loader_as_the_audits_is(
    mutation: Mutation | None, model: type[SetContract], fragment: str, tmp_path: Path
) -> None:
    """The graders' set goes through the one loader the audit's does, so it must meet the same refusals.

    Strict validation, a stray key said by its place among the keys and never by its text, and a
    set of the other shape refused by its first missing field.
    """

    source = QUESTIONS_FILE if mutation is None else PRODUCTION.path
    document = question_document(source)
    if mutation is not None:
        mutation(document)
    candidate = question_file(tmp_path / "candidate.yaml", document)

    with pytest.raises(ValueError, match=re.escape(fragment)) as refused:
        question_sets.read_set(candidate, model)

    assert "never read" not in str(refused.value)


def test_the_audits_reserved_overall_name_is_no_rule_on_a_graders_set(
    tmp_path: Path,
) -> None:
    """The reservation of pushback for the audit's overall is the audit's parameter, not the shared rule: a graders' candidate may name a choice so, and the shared loader reads it."""

    document = question_document(PRODUCTION.path)
    overall_as_choice(document)
    candidate = question_file(tmp_path / "candidate.yaml", document)

    read = question_sets.read_set(candidate, GraderSet)

    assert "pushback" in read.texts.skim.choices


@pytest.mark.parametrize(
    ("mutation", "code", "winner", "fragment"),
    [
        (reworded, 0, REWORDED, None),
        (None, 0, PRODUCTION.texts.skim.questions["winner"], None),
        (misnamed, 2, None, "not a name"),
    ],
    ids=[
        "a candidate is asked in its words",
        "a copy of the repository's file is asked in its words",
        "a question key that is no name is refused by its place",
    ],
)
def test_a_questions_file_is_asked_in_its_words_and_every_vote_carries_its_hash(
    mutation: Mutation | None,
    code: int,
    winner: str | None,
    fragment: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The set's hash derives from the file and never from a literal: the run asks in the file's words, and every vote carries the file's sha256, a copy of the repository's file its own bytes' hash too."""

    candidate = tmp_path / "candidate.yaml"
    if mutation is None:
        shutil.copy(PRODUCTION.path, candidate)
    else:
        document = question_document(PRODUCTION.path)
        mutation(document)
        question_file(candidate, document)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(
        tmp_path, profile, "--baseline", str(BASELINE), "--questions", str(candidate)
    )

    exit_code, _, err = ran(argv, tmp_path, monkeypatch)

    if fragment is not None:
        assert (exit_code, fragment in err, (tmp_path / "out").exists()) == (
            2,
            True,
            False,
        )
        return

    asked = [request["questions"][0]["instructions"] for request in sent(tmp_path)]
    carried = {vote["questions_sha256"] for vote in votes_in(tmp_path / "out")}
    assert (exit_code, asked[0], asked[3], carried) == (
        code,
        winner,
        winner,
        {hashlib.sha256(candidate.read_bytes()).hexdigest()},
    )


@pytest.mark.parametrize(
    "case",
    [
        Refused(
            {"plain.yaml": NO_LINES},
            "plain.yaml",
            [],
            False,
            ("--judges", "example:judge-1"),
            NOTHING_TO_GRADE,
        ),
        Refused(
            {"plain.yaml": NO_LINES},
            "plain.yaml",
            [],
            True,
            ("--judges", "example:judge-1"),
            NOTHING_TO_GRADE,
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--facts", "<blank>"],
            True,
            ("--judges", "example:judge-1"),
            "fact 2 is blank",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--facts", "<empty>"],
            True,
            ("--judges", "example:judge-1"),
            "no fact is given",
        ),
        Refused(
            {"base.yaml": "reader: [not, a, line]\n", "guide.yaml": GUIDE},
            "guide.yaml",
            [],
            True,
            ("--judges", "example:judge-1"),
            "base.yaml beside it: reader",
        ),
        Refused(
            {"base.yaml": BASE},
            "base.yaml",
            [],
            False,
            ("--judges", "example:judge-1"),
            "base.yaml: a fragment",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", "<missing>"],
            True,
            ("--judges", "example:judge-1"),
            "No such file",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", "<bytes>"],
            True,
            ("--judges", "example:judge-1"),
            "not UTF-8 text",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", "<blank>"],
            True,
            ("--judges", "example:judge-1"),
            "the baseline is blank",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", str(BASELINE), "--query", "<blank>"],
            False,
            ("--judges", "example:judge-1"),
            "the query is blank",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--reply", "<blank>"],
            False,
            ("--judges", "example:judge-1"),
            "the reply is blank",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", str(BASELINE)],
            False,
            ("--judges", "example:judge-1"),
            "skim needs --query",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--facts", str(FACTS_FILE)],
            False,
            ("--judges", "example:judge-1"),
            "facts needs --query",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--baseline", str(BASELINE), "--facts", str(FACTS_FILE)],
            False,
            ("--judges", "example:judge-1"),
            "skim and facts need --query",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            [],
            False,
            ("--judges", "example:judge-1", "example:judge-1"),
            "--judges: example:judge-1 named twice",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            [],
            False,
            ("--judges", "example: "),
            "argument --judges: has no model id after its group's name",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            [],
            False,
            ("--judges", "example:judge-1", "--judges", "example:judge-2"),
            "--judges is given twice",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["--out", "<tracked>"],
            False,
            ("--judges", "example:judge-1"),
            "where git would track it",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["<votes-there>"],
            False,
            ("--judges", "example:judge-1"),
            "is already there",
        ),
        Refused(
            {"base.yaml": BASE, "guide.yaml": GUIDE},
            "guide.yaml",
            ["<votes-link>"],
            False,
            ("--judges", "example:judge-1"),
            "is already there",
        ),
    ],
    ids=[
        "nothing to grade",
        "a query with no check lines to carry it",
        "a blank line among the facts",
        "an empty facts file",
        "a malformed base beside the profile, named by its own file",
        "base.yaml itself, a fragment",
        "a baseline file that is not there",
        "a baseline that is not UTF-8",
        "a blank baseline",
        "a blank query",
        "a blank reply",
        "a baseline without the query",
        "facts without the query",
        "both without the query",
        "a judge named twice",
        "a blank judge",
        "the judges flag given twice",
        "an --out git would track",
        "votes.jsonl already there",
        "a dangling link at votes.jsonl",
    ],
)
def test_what_cannot_be_graded_is_refused_at_the_command_line_before_any_worker(
    case: Refused, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed input found after the renders or the paid calls would cost them for nothing: each is a usage error, exit 2, with no render made and never a line of the profile echoed.

    The types the run holds refuse what the command line refuses, so no flag combination
    reaches a worker: skim and the facts grader without the query their prompts carry, a query
    with no check lines and nothing else to grade, a blank reply, baseline, query or fact, a judge twice or blank or the flag
    twice, and an output already there, a dangling link at its name included.
    """

    files, name, flags, query, judges, fragment = case
    blank = tmp_path / "blank.txt"
    blank.write_text(
        "a.txt is 2 KB\n\nb.txt is 5 KB\n" if "--facts" in flags else " \n",
        encoding="utf-8",
    )
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    raw = tmp_path / "raw.md"
    raw.write_bytes(b"\xff\xfe not text")
    given = {
        "<blank>": str(blank),
        "<empty>": str(empty),
        "<missing>": str(tmp_path / "missing.md"),
        "<bytes>": str(raw),
        "<tracked>": str(PACKAGE / "src" / "grade-out"),
    }
    profile = profile_file(tmp_path, files, name)
    kept = [given.get(flag, flag) for flag in flags if not flag.startswith("<votes")]
    argv = grade_argv(tmp_path, profile, *kept, judges=judges, query=query)
    if "<votes-there>" in flags:
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "votes.jsonl").write_text("", encoding="utf-8")
    if "<votes-link>" in flags:
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "votes.jsonl").symlink_to(tmp_path / "nowhere.jsonl")
    if "--reply" in flags:
        argv[argv.index(str(REPLY))] = str(blank)
        del argv[argv.index("--reply", 3) : argv.index("--reply", 3) + 2]

    code, _, err = ran(argv, tmp_path, monkeypatch)

    assert (
        code,
        fragment in err,
        READER in err,
        (tmp_path / "out" / "renders").exists(),
    ) == (
        2,
        True,
        False,
        False,
    ), err


def test_a_stale_generated_is_refused_before_any_worker_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker started over a schema module behind the contracts would crash on a field it cannot find, after the renders: the run refuses first, naming the module and the command, exit 2, with nothing made."""

    copy = tmp_path / "generated"
    shutil.copytree(GENERATED, copy)
    (copy / "sessions.schema.ts").unlink()
    monkeypatch.setattr(workers_module, "ROOT", tmp_path)
    monkeypatch.setattr(workers_module, "GENERATED", copy)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, "--baseline", str(BASELINE)),
        tmp_path,
        monkeypatch,
    )

    assert (code, err.splitlines()[-1], (tmp_path / "out").exists()) == (
        2,
        STALE,
        False,
    )


@pytest.mark.parametrize(
    ("raised", "words"),
    [
        (
            (errno.EACCES, PLANTED_STRERROR, str(GENERATED / "sessions.schema.ts")),
            "Permission denied",
        ),
        ((PLANTED_STRERROR,), "OSError"),
    ],
    ids=["a permission error naming the module", "an error with no errno, a library's"],
)
def test_a_generated_module_that_cannot_be_read_is_refused_by_its_place_and_the_errnos_kind(
    raised: tuple[object, ...],
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generated module the check cannot read ends the run before any worker: one line naming the module under generated/ and the errno's kind, the class alone for an error with no errno, never the error's own words nor the checkout's path.

    The line once named the folder alone, and for an error with no errno the wrapper's own
    class, PlacedError, since the second wrapper rendered the first.
    """

    read_bytes = Path.read_bytes

    def refused(path: Path) -> bytes:
        if path.parent.name == "generated" and path.name == "sessions.schema.ts":
            raise OSError(*raised)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", refused)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (
        code,
        err.splitlines()[-1],
        leaked(err),
        str(GENERATED) in err,
        (tmp_path / "out" / "votes.jsonl").exists(),
    ) == (1, f"grade: generated/sessions.schema.ts: {words}", False, False, False)


def test_an_answer_under_another_judge_is_a_failure_naming_the_judge_asked_and_is_never_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker answering under another model than the judge asked surfaced as a contract line naming neither, then as a line naming the worker's returned model, a stored value.

    It is a failure naming the judge asked and the question alone, exit 1, nothing kept, nothing
    published, and the returned model, a planted id here, is nowhere.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(
            tmp_path, profile, query=False, judges=("--judges", "example:judge-2")
        ),
        tmp_path,
        monkeypatch,
        classify=answering_with(lambda wire: {wire: NO}, requested_model=OTHER_JUDGE),
    )

    written = [path for path in (tmp_path / "out").rglob("*") if path.is_file()]
    assert (
        code,
        err.splitlines()[-1],
        answers_in(tmp_path / "out"),
        (tmp_path / "out" / "votes.jsonl").exists(),
    ) == (
        1,
        "grade: example:judge-2 was asked checklist line (c1, line 0) and another model answered it",
        0,
        False,
    )
    assert OTHER_JUDGE not in err
    assert not any(PLANTED.encode() in path.read_bytes() for path in written)


@pytest.mark.parametrize(
    "case",
    [
        Failing(
            READER,
            "[timeout]",
            None,
            False,
            "grade: render.mts timed out, exit 1, on the reply",
        ),
        Failing(
            "a reader [500]",
            "",
            None,
            False,
            "grade: example:judge-1 answered no question of skim winner (s1, sample A): failed on all 3 attempt(s): status 500",
        ),
        Failing(
            READER,
            "",
            None,
            True,
            "grade: render.mts refused, exit 1, before answering",
        ),
        Failing(
            READER,
            "",
            answering_with(
                lambda wire: {
                    wire: {
                        "type": "choice",
                        "choice": "unoffered",
                        "probabilities": {"unoffered": 1.0},
                        "confidence": None,
                    }
                }
            ),
            False,
            "grade: example:judge-1 answered skim winner (s1, sample A) outside the question: answer: answers over other classes than offered, or in another order",
        ),
        Failing(
            READER,
            "",
            answering_with(lambda _: {"zzz": NO}),
            False,
            "grade: example:judge-1 answered nothing under the wire name of skim winner (s1, sample A)",
        ),
    ],
    ids=[
        "the render worker times out",
        "a judge fails past the retries",
        "the render worker fails with no line, renders/ a regular file",
        "a class outside the question, a name the question never offers",
        "a record under another wire name",
    ],
)
def test_a_worker_or_judge_failure_is_exit_1_with_nothing_published_and_no_response_text_printed(
    case: Failing, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A votes.jsonl missing a judge's answers would score as if that judge had voted, and a route's or a worker's error may echo a reply.

    A render worker that dies or fails with no line, a judge the route failed, a record outside
    the question: each ends the run with exit 1, the reason last on stderr naming the worker, the
    question by its recorded and wire names and the kind alone, and no votes.jsonl nor a part of
    one, the planted sentence nowhere on stderr.
    """

    reader, reply_marker, classify, renders_as_file, last_line = case
    base = BASE.replace(READER, reader)
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    reply = tmp_path / "reply.md"
    reply.write_text(REPLY.read_text(encoding="utf-8") + reply_marker, encoding="utf-8")
    if renders_as_file:
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "renders").write_text("", encoding="utf-8")
    argv = grade_argv(tmp_path, profile, "--baseline", str(BASELINE))
    argv[argv.index(str(REPLY))] = str(reply)

    code, _, err = ran(argv, tmp_path, monkeypatch, classify=classify)

    out = tmp_path / "out"
    assert (
        code,
        err.splitlines()[-1],
        PLANTED in err,
        (out / "votes.jsonl").exists(),
        (out / "votes.jsonl.part").exists(),
    ) == (
        1,
        last_line,
        False,
        False,
        False,
    ), err


def test_the_part_file_is_removed_when_the_publish_itself_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename that fails after every answer came in would leave votes.jsonl.part beside no votes.jsonl: the part file goes on every failure path, and the failure names the place and the kind its errno derives, never the error's own words."""

    original = Path.replace

    def failing(self: Path, target: Path) -> Path:
        if self.name == "votes.jsonl.part":
            raise PermissionError(errno.EACCES, PLANTED_STRERROR, str(self))
        return original(self, target)

    monkeypatch.setattr(Path, "replace", failing)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    out = tmp_path / "out"
    assert (
        code,
        err.splitlines()[-1],
        leaked(err),
        (out / "votes.jsonl").exists(),
        (out / "votes.jsonl.part").exists(),
    ) == (
        1,
        f"grade: {out / 'votes.jsonl.part'}: Permission denied",
        False,
        False,
        False,
    )


def test_an_out_the_votes_cannot_land_in_is_refused_before_any_paid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A place the votes cannot be written at would be found at the publish, after every paid call: the part file is opened for writing before the first classify call, and a place that refuses it costs nothing, one line naming the place and the kind.

    The part file's name is taken by a link that leads to itself, which no user, root included,
    can open, so the pin holds wherever the tests run.
    """

    out = tmp_path / "out"
    out.mkdir()
    part = out / "votes.jsonl.part"
    part.symlink_to(part.name)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (
        code,
        err.splitlines()[-1],
        (tmp_path / "counts" / "requests.jsonl").exists(),
    ) == (
        1,
        f"grade: {part}: Too many levels of symbolic links",
        False,
    )


def classify_as(
    records: Callable[[ClassifyRequest], Iterator[Classification]],
) -> Classify:
    """A classify call writing `records` for each request."""

    def call(
        _posting: Posting,
        _texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        _window: int,
    ) -> Iterator[Classification]:
        for request in requests:
            yield from records(request)

    return call


def twice(request: ClassifyRequest) -> Iterator[Classification]:
    """Two answers for one request, outside the run's protocol."""

    yield answered(request.questions[0].name, NO)
    yield answered(request.questions[0].name, NO)


def held(_request: ClassifyRequest) -> Iterator[Classification]:
    """A held classification for every request."""

    yield Classification.model_validate(held_record())


def nothing(_request: ClassifyRequest) -> Iterator[Classification]:
    """No record for any request: a worker that ends its output with the requests open, which the runner takes as the run's end."""

    yield from ()


def once(request: ClassifyRequest) -> Iterator[Classification]:
    """One answer for each request, as a worker inside the protocol writes."""

    yield answered(request.questions[0].name, NO)


def test_a_call_the_runner_hands_up_is_no_answer_and_every_answer_still_arrives(
    tmp_path: Path,
) -> None:
    """The runner hands up a Called before each record it reads, for the flights' ramps; through() paces nothing by it and must take it as nothing, every answer arriving under its group's index and the run complete.

    A through() that read a group index off a Called stopped at the first answer with an
    AttributeError, and so would any consumer of resumed() that takes every outcome for a group's.
    """

    from thirdviewbench.profile.graders.run import through

    options = options_for(tmp_path)
    ask = checklist.asks(a_rendered("sample"), LINES, READER, PRODUCTION.texts)[0]
    stop = threading.Event()
    posting = Posting(
        "judge-1",
        ENDPOINTS[GROUP],
        options.retry,
        options.clock,
        stop,
        credentials=frozenset(),
    )
    arrived: list[int] = []

    through(
        options,
        partial(classify_as(once), posting, options.prompts.texts),
        "classify",
        [[ask.request]],
        stop,
        None,
        lambda _: "a question",
        lambda index, _record: arrived.append(index),
    )

    assert arrived == [0]


@pytest.mark.parametrize(
    ("classify", "pins", "last_line"),
    [
        (
            classify_as(twice),
            ("through", "grade"),
            "grade: classify answered outside the run: classify answered more records than asked",
        ),
        (
            classify_as(held),
            ("through",),
            "grade: classify answered outside the run: classify wrote a held record with no hold to wait on",
        ),
        (
            classify_as(nothing),
            ("grade",),
            "grade: classify ended the run before answering checklist line (c1, line 0)",
        ),
    ],
    ids=[
        "more records than asked",
        "a held record with no hold to wait on",
        "a run ended with a group open",
    ],
)
def test_a_worker_outside_the_runs_protocol_is_a_failure_named_by_kind(
    classify: Classify,
    pins: tuple[str, ...],
    last_line: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker outside the run's protocol was a ValueError out of grade and a run ended with a group open a KeyError, tracebacks both: each is a failure naming the worker and the kind or the group, exit 1, nothing published.

    The two protocol refusals are pinned at through() with no run hold, where the runner's
    ProtocolError becomes the GradeError: the extra answer does not depend on a hold, and the
    held record needs a run without one, which grade cannot be asked for.
    """

    from thirdviewbench.profile.graders.run import through

    if "through" in pins:
        options = options_for(tmp_path)
        ask = checklist.asks(a_rendered("sample"), LINES, READER, PRODUCTION.texts)[0]
        stop = threading.Event()
        posting = Posting(
            "judge-1",
            ENDPOINTS[GROUP],
            options.retry,
            options.clock,
            stop,
            credentials=frozenset(),
        )
        with pytest.raises(GradeError) as failure:
            through(
                options,
                partial(classify, posting, options.prompts.texts),
                "classify",
                [[ask.request]],
                stop,
                None,
                lambda _: "a question",
                lambda _index, _record: None,
            )
        assert str(failure.value) == last_line.removeprefix("grade: ")

    if "grade" not in pins:
        return

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, query=False),
        tmp_path,
        monkeypatch,
        classify=classify,
    )

    assert (
        code,
        err.splitlines()[-1],
        (tmp_path / "out" / "votes.jsonl").exists(),
    ) == (1, last_line, False)


@pytest.mark.parametrize(
    "under_out",
    [False, True],
    ids=["a temp folder elsewhere", "a temp folder under --out"],
)
def test_a_worker_that_cannot_start_is_named_with_the_kind_never_by_its_temp_path(
    under_out: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner opens a temp file for a worker's stderr before the worker starts, and a full temp folder failed it with the file's absolute path, which the command printed as the place.

    One under --out passed as a file of the run's own and was printed by --out's spelling. The
    failure is placed at the worker: the line names the worker's script and the kind its errno
    derives, and neither the temp path nor the error's own words reach stdout or stderr.
    """

    folder = tmp_path / "out" / "planted-temp" if under_out else Path("/planted-temp")

    def full(*_args: object, **_named: object) -> None:
        raise OSError(errno.ENOSPC, PLANTED_STRERROR, str(folder / "tmpexample"))

    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr(tempfile, "TemporaryFile", full)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, out, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (
        code,
        err.splitlines()[-1],
        leaked(out + err),
        "planted-temp" in out + err,
    ) == (1, f"grade: {WORKERS.render.name}: No space left on device", False, False)

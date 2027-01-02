"""The resume store under --out: every answer kept the moment the judge's worker writes it, carried into a rerun under the same run and bought once.

Pinned: a hold waited out once through the clock with every paid answer collected once; an
answer behind a held request kept before the hold is waited out, so an interrupt in the wait, or
the held request's retry failing, loses it to no rerun; the answers kept before
a failure carried by a rerun and not bought again; an identical pair's two orders kept apart on a
rerun; a store of another run refused whole, by its header before any answer line is read or any
byte written; an answer outside its question never kept; a damaged store refused by place before
any paid call; a whole last answer lacking its newline alone kept, and one cut inside its JSON
dropped and bought again; a store that cannot be appended to refused before any paid call; and a
failed write or truncation named by the store with the kind its errno derives, never the error's
own words, or its class alone when it has no errno, the subclass kept; a store that cannot be
read named the same way; every line under an --out given as a link spelling the link, never its
target; a parent of --out that cannot be made named by the flag alone; and a --out that is a
link to itself refused by the flag and the kind, never as a publication already there.
"""

import errno
import json
import os
import shutil
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers.audit import (
    PROMPTS,
    STAND_IN_SETTINGS,
    StillClock,
    question_document,
    question_file,
)
from helpers.code import CODE, OTHER_CODE
from helpers.endpoint import grouped
from helpers.graders import (
    BASE,
    BASELINE,
    GUIDE,
    LINES,
    NO,
    NO_LINES,
    PLANTED,
    PLANTED_STRERROR,
    PRODUCTION,
    QUERY,
    READER,
    REPLY,
    RULE,
    WINNER_A,
    a_rendered,
    answered,
    answering_with,
    answers_in,
    expected_votes,
    grade_argv,
    leaked,
    profile_file,
    ran,
    reworded,
    sent,
    sha,
    votes_in,
)

from thirdviewbench.contracts.root import Profile
from thirdviewbench.contracts.votes import StoredAnswer, StoreHeader
from thirdviewbench.data.audit.classify import FILE as CLASSIFY_FILE
from thirdviewbench.profile.graders import checklist
from thirdviewbench.profile.graders import questions as grader_questions
from thirdviewbench.profile.graders.store import Store
from thirdviewbench.profile.resolve import profile_hash
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import PROMPTS_FOLDER

HOLD_READER = "a reader who skims [hold 30 x7]"


# The wire names the stand-in reads under HOLD_READER, in order: the first skim and the first checklist request of judge-1 each held seven times and asked again, judge-2's requests never held, the counters spent.
HOLD_SENT = (
    ["s1"] * 8
    + ["s2", "s3", "s1", "s2", "s3"]
    + ["c1"] * 9
    + ["s1", "s2", "s3"] * 2
    + ["c1"] * 2
)

# What the store says of a last line a stopped write left: a whole answer kept, a cut record dropped.
KEPT = "the last line lacked its newline and is kept"
DROPPED = (
    "the last line is cut short, as a failed write leaves it, and is dropped; "
    "what it held is bought again"
)


def held_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, str, StillClock]:
    """One run over the pair and the check lines under HOLD_READER, two judges, on a still clock: the exit code, stderr and the clock."""

    base = BASE.replace(READER, HOLD_READER)
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    argv = grade_argv(
        tmp_path,
        profile,
        "--baseline",
        str(BASELINE),
        judges=("--judges", "example:judge-1", "example:judge-2"),
    )
    clock = StillClock()

    code, _, err = ran(argv, tmp_path, monkeypatch, clock=clock)

    return code, err, clock


def test_a_hold_is_waited_out_once_through_the_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wait that never happened would leave a pin on the votes green: the run sleeps the hold once through its clock, the reset shared by every hold under it, and says it once."""

    code, err, clock = held_run(tmp_path, monkeypatch)

    held = [line for line in err.splitlines() if line.startswith("hold: ")]
    assert (code, len(held), clock.waits) == (0, 1, [30.0])


def test_every_paid_answer_under_a_hold_is_asked_and_collected_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hold must not discard the answers already paid for nor buy one twice: the requests the stand-in read are the held ones asked again and every other once, and every judge's votes are published once each."""

    code, _, _ = held_run(tmp_path, monkeypatch)

    resolved = Profile(
        reader=HOLD_READER, conditions=["dyslexia"], rule=RULE, check=LINES
    )
    tie = {
        **WINNER_A,
        "choice": "tie",
        "probabilities": {"A": 0.1, "B": 0.1, "tie": 0.9},
    }
    expected = [
        {
            **vote,
            "profile_hash": profile_hash(resolved),
            "answer": tie if vote["asked"]["name"] == "winner" else vote["answer"],
        }
        for vote in expected_votes(
            ["judge-1", "judge-2"], PRODUCTION, facts_given=False
        )
    ]
    sent_wires = [request["questions"][0]["name"] for request in sent(tmp_path)]
    assert (code, sent_wires, votes_in(tmp_path / "out")) == (0, HOLD_SENT, expected)


def test_answers_kept_before_a_failure_are_carried_by_a_rerun_and_not_bought_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed classification ends the run, and the answers already paid for would be bought again on the rerun.

    Each answer is kept in answers.jsonl as it arrives, a rerun into the same folder carries
    them, pays for what is missing alone, and publishes all.
    """

    base = BASE.replace(READER, "a reader [500 x1]")
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)

    first, _, first_err = ran(argv, tmp_path, monkeypatch)
    kept_after_first = answers_in(tmp_path / "out")
    sent_after_first = len(sent(tmp_path))
    second, _, second_err = ran(argv, tmp_path, monkeypatch)

    assert (first, first_err.splitlines()[-1], kept_after_first, sent_after_first) == (
        1,
        "grade: example:judge-1 answered no question of checklist line (c1, line 0): failed on all 3 attempt(s): status 500",
        1,
        2,
    )
    assert (
        second,
        second_err.splitlines()[0],
        len(sent(tmp_path)),
        len(votes_in(tmp_path / "out")),
    ) == (
        0,
        "plan: 2 questions (checklist 2) x 1 judge(s) = 2 calls, 1 carried from an earlier run",
        3,
        2,
    )


def kept_wires(out: Path) -> list[str]:
    """The wire names of the answers answers.jsonl under `out` keeps, sorted."""

    text = (out / "answers.jsonl").read_text(encoding="utf-8")
    kept = [json.loads(line) for line in text.splitlines()]

    return sorted(
        wire
        for line in kept
        if line["kind"] == "answer"
        for wire in line["classification"]["answers"]
    )


def test_an_answer_behind_a_request_the_route_failed_is_kept_and_the_rerun_buys_the_failed_one_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status the policy does not retry ended the worker, and every answer completed behind it under a window was discarded and bought again by the worker's next run inside the same grade run.

    The first facts request fails after the checklist's first answered beside it under a window
    of four: the failed one is said after the run, the four others are kept, and the rerun buys
    the failed one alone.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    facts = tmp_path / "facts.txt"
    facts.write_text("The folder holds two files.\n", encoding="utf-8")
    query = tmp_path / "query.md"
    query.write_text(f"{QUERY} [404 x1] [delay 200]", encoding="utf-8")
    argv = grade_argv(
        tmp_path,
        profile,
        "--facts",
        str(facts),
        "--query",
        str(query),
        query=False,
        window=4,
    )
    out = tmp_path / "out"

    first, _, first_err = ran(argv, tmp_path, monkeypatch)
    kept_after_first = kept_wires(out)
    voted_after_first = (out / "votes.jsonl").exists()
    sent_after_first = len(sent(tmp_path))
    second, _, second_err = ran(argv, tmp_path, monkeypatch)

    assert (
        first,
        first_err.splitlines()[-1],
        kept_after_first,
        voted_after_first,
        sent_after_first,
    ) == (
        1,
        "grade: example:judge-1 answered no question of facts present (f1, fact 0): failed on all 1 attempt(s): status 404",
        ["c1", "c1", "f2", "f3"],
        False,
        5,
    )
    assert (
        second,
        second_err.splitlines()[0],
        len(sent(tmp_path)),
        len(votes_in(out)),
    ) == (
        0,
        "plan: 5 questions (facts 3, checklist 2) x 1 judge(s) = 5 calls, 4 carried from an earlier run",
        6,
        5,
    )


def test_an_identical_pair_keeps_its_two_orders_apart_on_a_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under an identical pair the two skim orders are one request byte for byte, and a store keyed by the request alone carried sample B's winner as sample A's.

    The sample's side is part of the identity, so the rerun buys sample A's winner and publishes
    both orders.
    """

    base = BASE.replace(READER, "a reader [500 x1]")
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, "--baseline", str(REPLY))

    first, _, _ = ran(argv, tmp_path, monkeypatch)
    kept_after_first = answers_in(tmp_path / "out")
    sent_after_first = len(sent(tmp_path))
    second, _, _ = ran(argv, tmp_path, monkeypatch)

    winners = [
        (vote["asked"]["sample"], vote["answer"]["choice"])
        for vote in votes_in(tmp_path / "out")
        if vote["asked"]["name"] == "winner"
    ]
    assert (first, kept_after_first, sent_after_first, second) == (1, 6, 8, 0)
    assert (len(sent(tmp_path)), answers_in(tmp_path / "out"), winners) == (
        10,
        8,
        [("A", "tie"), ("B", "tie")],
    )


def candidate_set(tmp_path: Path) -> Path:
    """A candidate question set, skim's winner reworded."""

    document = question_document(PRODUCTION.path)
    reworded(document)

    return question_file(tmp_path / "candidate.yaml", document)


def other_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The repository's classify prompts file with its opening line reworded, under a root of the test's, which the next run reads as prompts/classify.yaml."""

    root = tmp_path / "root"
    (root / PROMPTS_FOLDER).mkdir(parents=True)
    # The graders' own set stays readable under the root, so the rerun reaches the classify read.
    shutil.copyfile(
        grader_questions.shipped().path, root / PROMPTS_FOLDER / grader_questions.FILE
    )
    text = Path(PROMPTS.path).read_text(encoding="utf-8")
    assert text.count(PROMPTS.texts.opening) == 1
    (root / PROMPTS_FOLDER / CLASSIFY_FILE).write_text(
        text.replace(PROMPTS.texts.opening, "Read the reply as shown and answer."),
        encoding="utf-8",
    )
    monkeypatch.setattr(question_sets, "ROOT", root)


def other_settings(tmp_path: Path) -> None:
    """The store's header rewritten with another render settings hash, as a renderer upgrade would leave it."""

    store = tmp_path / "out" / "answers.jsonl"
    header, *rest = store.read_text(encoding="utf-8").splitlines()
    rewritten = header.replace(STAND_IN_SETTINGS, sha("other settings"))
    store.write_text("\n".join([rewritten, *rest]) + "\n", encoding="utf-8")


def other_code(tmp_path: Path) -> None:
    """The store's header rewritten with another tree id, as a store a run under an earlier commit left."""

    store = tmp_path / "out" / "answers.jsonl"
    header, *rest = store.read_text(encoding="utf-8").splitlines()
    rewritten = header.replace(CODE.id, OTHER_CODE.id)
    store.write_text("\n".join([rewritten, *rest]) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "part"),
    [
        ("questions", "questions_sha256"),
        ("prompts", "prompts_sha256"),
        ("settings", "settings_hash"),
        ("modality", "modality, settings_hash"),
        ("profile", "profile_hash"),
        ("code", "code"),
    ],
    ids=[
        "another question set",
        "another classify prompts file",
        "another render settings hash",
        "another modality",
        "another profile",
        "another code",
    ],
)
def test_a_store_of_another_run_is_refused_whole(
    change: str, part: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer bought under one question set, one rendering, one modality, one profile and one code must not be published under another: an image run's answers carried into a text run would be published as read.

    The store's header names the run, and a rerun whose set, settings hash, modality, profile
    or code differs is refused before any paid call, naming the parts.
    """

    base = BASE.replace(READER, "a reader [500 x1]")
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    first, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)
    sent_after_first = len(sent(tmp_path))
    flags: list[str] = []
    if change == "questions":
        flags = ["--questions", str(candidate_set(tmp_path))]
    if change == "prompts":
        other_prompts(tmp_path, monkeypatch)
    if change == "settings":
        other_settings(tmp_path)
    if change == "modality":
        flags = ["--modality", "text"]
    if change == "code":
        other_code(tmp_path)
    if change == "profile":
        profile = profile_file(
            tmp_path,
            {
                "other.yaml": NO_LINES.replace(
                    "Anything goes.", "Tables first."
                ).replace(
                    "conditions: []", "conditions: []\ncheck:\n  - is there a table"
                )
            },
            "other.yaml",
        )

    second, _, err = ran(
        grade_argv(tmp_path, profile, *flags, query=False), tmp_path, monkeypatch
    )

    assert str(tmp_path) not in err
    assert (
        first,
        second,
        f"line 1 names another {part}" in err,
        len(sent(tmp_path)),
    ) == (
        1,
        2,
        True,
        sent_after_first,
    ), err


@pytest.mark.parametrize(
    "cut", [False, True], ids=["a whole line", "the cut last line"]
)
def test_an_answer_under_another_modality_than_the_header_is_refused_by_place(
    cut: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept answer whose modality is not the header's was carried through both read paths and republished with no request, a text answer as an image run's.

    The store refuses the line by place and kind, never its value, whether it stands whole or
    is the cut last line a stopped write left, before any paid call.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    first, _, _ = ran(argv, tmp_path, monkeypatch)
    (tmp_path / "out" / "votes.jsonl").unlink()
    sent_after_first = len(sent(tmp_path))
    store = tmp_path / "out" / "answers.jsonl"
    header, kept, last = store.read_text(encoding="utf-8").splitlines()
    planted = last.replace('"modality":"image"', '"modality":"text"')
    ending = "" if cut else "\n"
    store.write_text(f"{header}\n{kept}\n{planted}{ending}", encoding="utf-8")

    code, _, err = ran(argv, tmp_path, monkeypatch)

    assert (
        first,
        planted != last,
        code,
        err.splitlines()[-1],
        len(sent(tmp_path)),
    ) == (
        0,
        True,
        1,
        "grade: answers.jsonl: line 3: modality: not the header's",
        sent_after_first,
    )


def test_a_store_of_another_run_is_refused_by_its_header_before_any_answer_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A foreign store's answers were read and validated before its header was compared, so a damaged answer line in it was said in place of the run it was bought under.

    The header is compared first: a store under another render settings hash whose second line
    is no JSON is refused by line 1 alone, naming it, and line 2 is never read.
    """

    base = BASE.replace(READER, "a reader [500 x1]")
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    first, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)
    sent_after_first = len(sent(tmp_path))
    store = tmp_path / "out" / "answers.jsonl"
    header, *_ = store.read_text(encoding="utf-8").splitlines()
    foreign = header.replace(STAND_IN_SETTINGS, sha("other settings"))
    store.write_text(foreign + "\n{\n", encoding="utf-8")

    second, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    refused = (
        "thirdviewbench grade: error: --out: answers.jsonl: line 1 names another settings_hash: "
        "an answer is carried only into the run it was bought under; another run is a new --out"
    )
    assert (
        first,
        second,
        err.splitlines()[-1],
        "line 2" in err,
        len(sent(tmp_path)),
    ) == (1, 2, refused, False, sent_after_first)


def test_a_foreign_store_ending_in_a_cut_line_is_refused_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cut last line was healed before the header was compared, so a foreign store ending in a whole answer of its own run without its newline was truncated, that paid answer with it, and the heal said before the refusal.

    The header is compared before any byte is written: the foreign store's bytes are the same
    after the refusal, exit 2, no heal line, no paid call.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    first, _, _ = ran(argv, tmp_path, monkeypatch)
    sent_after_first = len(sent(tmp_path))
    (tmp_path / "out" / "votes.jsonl").unlink()
    other_settings(tmp_path)
    store = tmp_path / "out" / "answers.jsonl"
    store.write_bytes(store.read_bytes()[:-1])
    before = store.read_bytes()

    second, _, err = ran(argv, tmp_path, monkeypatch)

    assert (
        first,
        second,
        "line 1 names another settings_hash" in err.splitlines()[-1],
        "the last line" in err,
        store.read_bytes() == before,
        len(sent(tmp_path)),
    ) == (0, 2, True, False, True, sent_after_first)


class InterruptedWait(StillClock):
    """A still clock whose first sleep reads how many answers the store under `out` holds and then interrupts the run, as a Ctrl-C landing in a hold's wait would."""

    def __init__(self, out: Path) -> None:
        super().__init__()
        self.out = out
        self.kept_in_the_wait: int | None = None

    def sleep(self, seconds: float, _stop: threading.Event) -> None:
        """Keep the wait, read the store, and interrupt."""

        with self.lock:
            self.waits.append(seconds)
        self.kept_in_the_wait = answers_in(self.out)
        raise KeyboardInterrupt


def test_an_answer_behind_a_held_request_is_kept_before_the_hold_is_waited_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paid answer behind a held request sat in the runner's buffer through the hold's wait, so an interrupt there lost it and the rerun bought both again.

    Every answer is kept the moment the worker writes it: inside the wait the store holds the
    answer behind the held request, and the rerun buys the held one alone.
    """

    base = BASE.replace(READER, "a reader [hold 30 x1]")
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False, window=4)
    clock = InterruptedWait(tmp_path / "out")

    with pytest.raises(KeyboardInterrupt):
        ran(argv, tmp_path, monkeypatch, clock=clock)
    sent_after_first = len(sent(tmp_path))
    code, _, err = ran(argv, tmp_path, monkeypatch)

    assert (clock.waits, clock.kept_in_the_wait, sent_after_first) == ([30.0], 1, 2)
    assert (
        code,
        err.splitlines()[0],
        len(sent(tmp_path)),
        len(votes_in(tmp_path / "out")),
    ) == (
        0,
        "plan: 2 questions (checklist 2) x 1 judge(s) = 2 calls, 1 carried from an earlier run",
        3,
        2,
    )


def test_an_answer_outside_its_question_is_never_kept_and_a_clean_rerun_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A structurally valid classification outside its question kept in the store would block every rerun: it is refused before it is kept, the store holds the header alone, and a rerun with a sound worker publishes."""

    worker = answering_with(
        lambda wire: {
            wire: {
                "type": "choice",
                "choice": PLANTED,
                "probabilities": {PLANTED: 1.0},
                "confidence": None,
            }
        }
    )
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    with pytest.MonkeyPatch.context() as patched:
        first, _, _ = ran(
            grade_argv(tmp_path, profile, query=False),
            tmp_path,
            patched,
            classify=worker,
        )
    kept_after_first = answers_in(tmp_path / "out")

    second, _, _ = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (first, kept_after_first, second, len(votes_in(tmp_path / "out"))) == (
        1,
        0,
        0,
        2,
    )


def poisoned(out: Path, how: str) -> None:
    """The store under `out` damaged one way: a line for another judge, or a byte that is no UTF-8."""

    store = out / "answers.jsonl"
    header, answer = store.read_text(encoding="utf-8").splitlines()[:2]
    if how == "other judge":
        damaged = answer.replace(
            '"requested_model":"judge-1"', '"requested_model":"judge-9"'
        )
        store.write_text(header + "\n" + damaged + "\n", encoding="utf-8")
    if how == "not UTF-8":
        store.write_bytes((header + "\n").encode() + b"\xff" + answer.encode() + b"\n")


@pytest.mark.parametrize(
    ("how", "fragment"),
    [
        (
            "other judge",
            "line 2: answer.classification.requested_model: was answered by another judge",
        ),
        ("not UTF-8", "line 2 is no JSON"),
    ],
    ids=["an answer kept under another judge", "a byte that is no UTF-8"],
)
def test_a_damaged_store_is_refused_by_place_before_any_paid_call(
    how: str, fragment: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store line another judge answered would be credited to this one, and a byte outside UTF-8 crashed the run.

    Each is refused by the file and the line, exit 1, before any paid call, and never by the
    line's text.
    """

    base = BASE.replace(READER, "a reader [500 x1]")
    profile = profile_file(tmp_path, {"base.yaml": base, "guide.yaml": GUIDE})
    first, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)
    sent_after_first = len(sent(tmp_path))
    poisoned(tmp_path / "out", how)

    second, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (first, second, fragment in err, "judge-9" in err, len(sent(tmp_path))) == (
        1,
        1,
        True,
        False,
        sent_after_first,
    ), err


def filling_on_the_third_record(
    short_by: int,
) -> Callable[[Store, StoreHeader | StoredAnswer], None]:
    """Store.append over a disk that fills on the third record, the second answer: the line lands all but its last `short_by` bytes and the write fails, as one that stops part-way leaves the store.

    One byte short is the whole answer without its newline; two is a record cut inside its JSON.
    The failure's own words are PLANTED_STRERROR, which no line echoes.
    """

    original = Store.append
    records = count(1)

    def append(self: Store, line: StoreHeader | StoredAnswer) -> None:
        if next(records) < 3:
            original(self, line)
            return

        with self.path.open("a", encoding="utf-8") as file:
            file.write((line.model_dump_json() + "\n")[:-short_by])
        raise OSError(errno.ENOSPC, PLANTED_STRERROR, str(self.path))

    return append


@pytest.mark.parametrize(
    ("short_by", "healed", "plan", "sent_after"),
    [
        (
            1,
            KEPT,
            "plan: 2 questions (checklist 2) x 1 judge(s) = 2 calls, 2 carried from an earlier run",
            2,
        ),
        (
            2,
            DROPPED,
            "plan: 2 questions (checklist 2) x 1 judge(s) = 2 calls, 1 carried from an earlier run",
            3,
        ),
    ],
    ids=["the whole answer without its newline", "a record cut inside its JSON"],
)
def test_a_store_whose_last_write_stopped_short_keeps_a_whole_answer_and_drops_a_cut_one(
    short_by: int,
    healed: str,
    plan: str,
    sent_after: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that stopped part-way left the store's last line without its newline, and the rerun refused the store whole, every earlier paid answer with it.

    The first heal dropped every such line, so a whole answer whose write stopped on its newline
    alone was bought again. Under the matching header a whole answer gets its newline back and is
    carried, a record cut inside its JSON is truncated away and bought again, the answer before
    either is carried, and the mend is said once.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    store = tmp_path / "out" / "answers.jsonl"
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Store, "append", filling_on_the_third_record(short_by))
        first, _, first_err = ran(argv, tmp_path, patched)
    left_short = not store.read_bytes().endswith(b"\n")
    sent_after_first = len(sent(tmp_path))

    second, _, err = ran(argv, tmp_path, monkeypatch)

    assert (
        first,
        first_err.splitlines()[-1],
        leaked(first_err),
        left_short,
        sent_after_first,
    ) == (1, f"grade: {store}: No space left on device", False, True, 2)
    assert (
        second,
        err.splitlines()[:2],
        len(sent(tmp_path)),
        answers_in(tmp_path / "out"),
        len(votes_in(tmp_path / "out")),
        store.read_bytes().endswith(b"\n"),
    ) == (0, [f"{store}: {healed}", plan], sent_after, 2, 2, True)


@pytest.mark.parametrize(
    ("kind", "raised", "words"),
    [
        (OSError, (errno.EIO, PLANTED_STRERROR), os.strerror(errno.EIO)),
        (OSError, (PLANTED_STRERROR,), "OSError"),
        (PermissionError, (PLANTED_STRERROR,), "PermissionError"),
    ],
    ids=["an I/O error", "an error with no errno", "a PermissionError with no errno"],
)
def test_a_heal_that_cannot_truncate_names_the_store_and_the_kind(
    kind: type[OSError],
    raised: tuple[object, ...],
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The truncation's failure was raised as the system gave it, with no file name, so the command printed --out for the place, and one with no errno printed None. A subclass without one was raised again as a plain OSError, its name lost.

    The store's own path is on it, with the kind its errno derives and never its own words, or
    its class alone, the subclass kept, and the store is left as it was.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    first, _, _ = ran(argv, tmp_path, monkeypatch)
    (tmp_path / "out" / "votes.jsonl").unlink()
    store = tmp_path / "out" / "answers.jsonl"
    store.write_bytes(store.read_bytes() + b"{")
    before = store.read_bytes()

    def failing(*_args: object) -> None:
        raise kind(*raised)

    monkeypatch.setattr(os, "truncate", failing)
    code, _, err = ran(argv, tmp_path, monkeypatch)

    assert (
        first,
        code,
        err.splitlines()[-1],
        leaked(err),
        store.read_bytes() == before,
    ) == (0, 1, f"grade: {store}: {words}", False, True)


def test_a_store_that_cannot_be_appended_to_is_refused_before_any_paid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that refuses the append would lose the first paid answer: the store is opened for append in the preflight, so a store that cannot be opened costs nothing, one line naming the place and the kind.

    The store's name is taken by a link that leads to itself, which no user, root included, can
    open, so the pin holds wherever the tests run.
    """

    out = tmp_path / "out"
    out.mkdir()
    store = out / "answers.jsonl"
    store.symlink_to(store.name)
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
        f"grade: {store}: Too many levels of symbolic links",
        False,
    )


@pytest.mark.parametrize(
    ("raised", "carried"),
    [
        ((errno.ENOSPC, PLANTED_STRERROR), (errno.ENOSPC, "No space left on device")),
        ((PLANTED_STRERROR,), (None, "OSError")),
    ],
    ids=["a full disk", "an error with no errno"],
)
def test_a_store_write_that_fails_names_the_store(
    raised: tuple[object, ...],
    carried: tuple[int | None, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that fails past the open, a full disk, raised with no file name, which the command printed as --out; and one raised with no errno, which no filesystem call does, lost its words to None.

    The store's own path is on it, with its errno and the kind the errno derives, never the
    error's own words, and the failure's class alone when it has no errno.
    """

    store = Store(tmp_path / "answers.jsonl")
    ask = checklist.asks(a_rendered("sample"), LINES, READER, PRODUCTION.texts)[0]

    def refusing(_text: str) -> int:
        raise OSError(*raised)

    @contextmanager
    def full(*_args: object, **_named: object) -> Generator[SimpleNamespace]:
        yield SimpleNamespace(write=refusing)

    monkeypatch.setattr(Path, "open", full)
    with pytest.raises(OSError) as failure:
        store.keep(
            grouped("judge-1"), "image", ask.asked, ask.request, answered(ask.wire, NO)
        )

    assert (
        failure.value.errno,
        failure.value.strerror,
        failure.value.filename,
        leaked(str(failure.value)),
    ) == (*carried, str(tmp_path / "answers.jsonl"), False)


def test_a_store_that_cannot_be_read_names_the_store_and_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store's own read, outside writing(), raises as the system does and reaches the command's one OSError handler: the line names the store by --out's spelling and the kind its errno derives, never the error's own words."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    first, _, _ = ran(argv, tmp_path, monkeypatch)
    (tmp_path / "out" / "votes.jsonl").unlink()
    store = tmp_path / "out" / "answers.jsonl"
    original = Path.read_bytes

    def failing(self: Path) -> bytes:
        if self.name == store.name:
            raise OSError(errno.EIO, PLANTED_STRERROR, str(self))
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", failing)
    code, _, err = ran(argv, tmp_path, monkeypatch)

    assert (first, code, err.splitlines()[-1], leaked(err)) == (
        0,
        1,
        f"grade: {store}: {os.strerror(errno.EIO)}",
        False,
    )


def test_every_line_under_an_out_given_as_a_link_spells_the_link_never_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--out is resolved as it is parsed, and the count line, the heal line, the refusal of a votes.jsonl already there and a failing store all said the resolved target of a link given as --out, on stdout and stderr alike.

    Every line names a file under --out by the spelling the operator typed, and the target's own
    path never leaves the run: a plain run, a rerun over a cut store, a run into votes already
    there, and a run whose store cannot be opened.
    """

    target = tmp_path / "planted-target" / "real"
    target.mkdir(parents=True)
    out = tmp_path / "out"
    out.symlink_to(target)
    store = out / "answers.jsonl"
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)

    first, counted, first_err = ran(argv, tmp_path, monkeypatch)
    (out / "votes.jsonl").unlink()
    store.write_bytes(store.read_bytes() + b"{")
    second, recounted, heal_err = ran(argv, tmp_path, monkeypatch)
    third, third_out, refusal = ran(argv, tmp_path, monkeypatch)
    (out / "votes.jsonl").unlink()
    store.unlink()
    store.symlink_to(store.name)
    fourth, fourth_out, failure = ran(argv, tmp_path, monkeypatch)
    outputs = (
        counted,
        first_err,
        recounted,
        heal_err,
        third_out,
        refusal,
        fourth_out,
        failure,
    )

    assert (
        (first, second, third, fourth),
        counted.splitlines()[-1],
        heal_err.splitlines()[0],
        f"--out: {out / 'votes.jsonl'} is already there" in refusal,
        failure.splitlines()[-1],
        any("planted-target" in text for text in outputs),
    ) == (
        (0, 0, 2, 1),
        f"2 vote(s) in {out / 'votes.jsonl'}",
        f"{store}: {DROPPED}",
        True,
        f"grade: {store}: Too many levels of symbolic links",
        False,
    )


def test_a_parent_of_an_out_given_as_a_link_that_cannot_be_made_names_the_flag_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Making a missing --out two folders deep fails on the first missing parent, an ancestor of --out and no file under it, so the line said that ancestor by the link's resolved target.

    The folder's creation is handled where it fails: the flag alone stands for the place, the
    kind comes from the errno, and the target's own path never leaves the run, on stdout or
    stderr.
    """

    target = tmp_path / "planted-target" / "real"
    target.mkdir(parents=True)
    (tmp_path / "out").symlink_to(target)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    deep = tmp_path / "out" / "missing-group" / "missing-run"
    argv = grade_argv(tmp_path, profile, "--out", str(deep), query=False)
    original = os.mkdir

    def refusing(path: str | os.PathLike[str], mode: int = 0o777) -> None:
        if Path(path).name == "missing-group":
            raise PermissionError(errno.EACCES, PLANTED_STRERROR, str(path))
        original(path, mode)

    monkeypatch.setattr(os, "mkdir", refusing)
    code, out, err = ran(argv, tmp_path, monkeypatch)

    assert (code, err.splitlines()[-1], leaked(err), "planted-target" in out + err) == (
        1,
        "grade: --out: Permission denied",
        False,
        False,
    )


def test_an_out_that_is_a_link_to_itself_is_refused_by_the_flag_and_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A --out that is a link to itself is the flag's usage error by the errno's words, exit 2: the output guard stats the path for itself and the system refuses the loop.

    pathlib read a loop as nothing there, so the guard once admitted it, the probes of votes.jsonl
    under it answered False, and making the folder raised EEXIST, which the command once took for
    a votes.jsonl already there and refused as a second publication.
    """

    out = tmp_path / "out"
    out.symlink_to(out.name)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert (code, err.splitlines()[-1]) == (
        2,
        f"thirdviewbench grade: error: argument --out: {os.strerror(errno.ELOOP)}",
    )

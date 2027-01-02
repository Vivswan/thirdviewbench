"""thirdviewbench calibrate over the hand-written example: what the command writes, says and refuses, with no model called.

Pinned: the record written whole under --out, the same bytes on a second run and equal to the
library's own over the same inputs, each profile's verdict on stdout with its failing columns;
stale votes and unmatched label columns said once on stderr; every usage refusal at the command
line by flag, place and kind before any record, no cell, hash or text in it; and a record the
out folder cannot take as exit 1 named by the flag.
"""

import io
import json
import shutil
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from helpers.calibrate import (
    CONTROL,
    GUIDE,
    LABELS,
    NEUTRAL,
    PROFILE_FILES,
    REPLIES,
    check_keys,
    expected_rows,
    labels_text,
    named_profiles,
)
from helpers.calibrate_votes import (
    GUIDE_NAMED,
    JUDGES,
    current,
    placed,
    run_votes,
    stored_replies,
    votes_for,
)
from helpers.endpoint import GROUP
from helpers.graders import PRODUCTION

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.calibration_gate import GateRecord
from thirdviewbench.contracts.score import SCORING_VERSION
from thirdviewbench.contracts.votes import Vote
from thirdviewbench.profile.graders import questions as grader_questions
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.score.calibrate import GATE_FILE
from thirdviewbench.score.calibrate_agreement import gate
from thirdviewbench.score.calibrate_labels import read_labels
from thirdviewbench.score.pass_lines import PASS_LINES

# How the command's refusals open.
USAGE = "thirdviewbench calibrate: error: "

# The votes every judge casts under the three profiles, by run folder as the command line names it: the profile's stem and the reply.
RUNS = "runs"


def run_folders(tmp_path: Path) -> list[str]:
    """The example's grade runs written under tmp_path as run folders, each with its votes.jsonl, their paths as the command line gives them, in order."""

    folders = []
    for (name, reply), votes in votes_for(named_profiles(), stored_replies()).items():
        folder = tmp_path / RUNS / name.rpartition("/")[2] / reply
        folder.mkdir(parents=True)
        lines = "".join(vote.model_dump_json() + "\n" for vote in votes)
        (folder / "votes.jsonl").write_text(lines, encoding="utf-8")
        folders.append(str(folder))

    return folders


def argv(
    tmp_path: Path,
    folders: list[str],
    *flags: str,
    judges: tuple[str, ...] = JUDGES,
    labels: Path = LABELS,
    replies: Path = REPLIES,
    profiles: tuple[Path, ...] = PROFILE_FILES,
    out: str | None = None,
) -> list[str]:
    """The command line of one gate run over the example, writing under tmp_path/out unless told where."""

    return [
        "calibrate",
        "--votes",
        *folders,
        "--replies",
        str(replies),
        "--labels",
        str(labels),
        "--profile",
        *(str(profile) for profile in profiles),
        "--judges",
        *(f"{GROUP}:{judge}" for judge in judges),
        "--out",
        out if out is not None else str(tmp_path / "out"),
        *flags,
    ]


def ran(line: list[str]) -> tuple[int | str | None, list[str], list[str]]:
    """The command as its line runs it: the exit code, stdout's lines and stderr's."""

    out, err = io.StringIO(), io.StringIO()
    code: int | str | None = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            args = build_parser().parse_args(line)
            args.run(args)
        except SystemExit as exited:
            code = exited.code

    return code, out.getvalue().splitlines(), err.getvalue().splitlines()


def test_the_command_writes_the_record_whole_and_says_each_profiles_verdict(
    tmp_path: Path,
) -> None:
    """The record under --out is the library's over the same inputs, byte for byte the same on a second run, and stdout names each profile's verdict with its failing columns and where the record went."""

    folders = run_folders(tmp_path)
    first = ran(argv(tmp_path, folders))
    second = ran(argv(tmp_path, folders, out=str(tmp_path / "again")))
    written = (tmp_path / "out" / GATE_FILE).read_bytes()
    expected = gate(
        named_profiles(),
        placed(votes_for(named_profiles(), stored_replies())),
        stored_replies(),
        read_labels(LABELS),
        current(),
    )

    assert (first, written == (tmp_path / "again" / GATE_FILE).read_bytes()) == (
        (
            0,
            [
                "baselines/neutral: greyed: check line 0 8/10",
                "example/control: calibrated",
                "example/guide: calibrated",
                f"gate record in {tmp_path / 'out'}/{GATE_FILE}",
            ],
            [
                "6 skim pair(s) left out over the profiles: no reader preference in the skim cells",
            ],
        ),
        True,
    )
    assert second[0] == 0
    assert GateRecord.model_validate_json(written) == expected
    assert written == (expected.model_dump_json(indent=2) + "\n").encode("utf-8")


def test_stale_votes_and_unmatched_columns_are_said_once_on_stderr(
    tmp_path: Path,
) -> None:
    """Under a panel of the contrarian alone the other judges' votes are stale and every profile greys by its columns; a label column no line carries is counted; each is one stderr line with a count and no name."""

    folders = run_folders(tmp_path)
    keys = check_keys(named_profiles())
    stray = keys[0].model_copy(update={"text_hash": "f" * 64})
    labels = tmp_path / "labels.csv"
    labels.write_text(
        labels_text(
            [*keys, stray],
            [
                row.model_copy(update={"checks": [*row.checks, "na"]})
                for row in expected_rows()
            ],
        ),
        encoding="utf-8",
    )

    code, out, err = ran(argv(tmp_path, folders, judges=("judge-2",), labels=labels))

    assert (code, out, err) == (
        0,
        [
            "baselines/neutral: greyed: skim 7/14 against the word-count baseline's 10, facts 0/18, check line 0 0/10",
            "example/control: greyed: skim 7/14 against the word-count baseline's 10, facts 0/18, check line 0 0/18",
            "example/guide: greyed: skim 7/14 against the word-count baseline's 10, facts 0/18, check line 0 0/10, check line 1 0/18",
            f"gate record in {tmp_path / 'out'}/{GATE_FILE}",
        ],
        [
            "792 stale vote(s) left out: by a judge outside --judges, or under another question set, classify prompts file or modality",
            "--labels: 1 check column(s) match no line of the profiles given",
            "6 skim pair(s) left out over the profiles: no reader preference in the skim cells",
        ],
    )


def with_stray_entry(folder: Path) -> None:
    """A file where a pair folder goes."""

    (folder / "notes.txt").write_text("a note\n", encoding="utf-8")


def with_one_reply(folder: Path) -> None:
    """A pair folder holding one reply."""

    (folder / "pair-1" / "r02.md").unlink()


def with_a_text_again(folder: Path) -> None:
    """Two replies of one text."""

    (folder / "pair-2" / "r03.md").write_bytes(
        (folder / "pair-1" / "r01.md").read_bytes()
    )


def with_an_id_again(folder: Path) -> None:
    """A reply id two pair folders hold."""

    (folder / "pair-2" / "r03.md").rename(folder / "pair-2" / "r01.md")


def with_bytes(folder: Path) -> None:
    """A reply that is not UTF-8."""

    (folder / "pair-1" / "r01.md").write_bytes(b"\xff\xfe")


def with_blank(folder: Path) -> None:
    """A blank reply."""

    (folder / "pair-1" / "r01.md").write_text("  \n", encoding="utf-8")


def replies_changed(tmp_path: Path, change: Callable[[Path], None]) -> Path:
    """A copy of the example's replies folder under tmp_path with one change."""

    copy = tmp_path / "replies"
    shutil.copytree(REPLIES, copy)
    change(copy)

    return copy


REPLIES_REFUSED: list[tuple[str, Callable[[Path], None], str]] = [
    ("stray entry", with_stray_entry, "--replies: entry 1 is no pair folder"),
    (
        "one reply",
        with_one_reply,
        "--replies: pair folder 1 holds 1 reply file(s), 2 wanted",
    ),
    (
        "text again",
        with_a_text_again,
        "--replies: pair folder 2, entry 1: the text of an earlier reply",
    ),
    (
        "id again",
        with_an_id_again,
        "--replies: pair folder 2, entry 1: a reply id an earlier entry holds",
    ),
    (
        "not UTF-8",
        with_bytes,
        "--replies: pair folder 1, entry 1: not UTF-8 text, invalid start byte at byte 0",
    ),
    ("blank", with_blank, "--replies: pair folder 1, entry 1: blank"),
]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(change, expected, id=name)
        for name, change, expected in REPLIES_REFUSED
    ],
)
def test_a_replies_folder_outside_its_shape_is_refused_by_entry_and_kind(
    tmp_path: Path, change: Callable[[Path], None], expected: str
) -> None:
    """A folder the gate read loosely would pair replies wrongly or in silence: each shape fault is refused by the entry's position and the kind, never by a name or a text, and no record is written."""

    folders = run_folders(tmp_path)
    replies = replies_changed(tmp_path, change)

    code, out, err = ran(argv(tmp_path, folders, replies=replies))

    assert (code, out, err[-1], (tmp_path / "out").exists()) == (
        2,
        [],
        USAGE + expected,
        False,
    )


def votes_line(folder: Path, text: str) -> None:
    """The run folder's first vote line replaced."""

    file = folder / "votes.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines()
    file.write_text(
        "".join(line + "\n" for line in [text, *lines[1:]]), encoding="utf-8"
    )


def without_judge(folder: Path) -> None:
    """The first vote with no judge field."""

    first = json.loads(
        (folder / "votes.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    del first["judge"]
    votes_line(folder, json.dumps(first))


def under_other_profile(folder: Path) -> None:
    """The first vote under a profile hash none of --profile resolves to."""

    first = json.loads(
        (folder / "votes.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    first["profile_hash"] = "0" * 64
    votes_line(folder, json.dumps(first))


def emptied(folder: Path) -> None:
    """The votes file with no bytes."""

    (folder / "votes.jsonl").write_bytes(b"")


VOTES_REFUSED: list[tuple[str, Callable[[Path], None], str]] = [
    (
        "no votes file",
        lambda folder: (folder / "votes.jsonl").unlink(),
        "--votes: {run}/votes.jsonl: No such file or directory",
    ),
    (
        "no vote",
        emptied,
        "--votes: {run}/votes.jsonl: holds no vote",
    ),
    (
        "no JSON",
        lambda folder: votes_line(folder, "{not json"),
        "--votes: {run}/votes.jsonl:1: no JSON",
    ),
    (
        "outside the contract",
        without_judge,
        "--votes: {run}/votes.jsonl:1: judge: missing",
    ),
    (
        "other profile",
        under_other_profile,
        "{run}/votes.jsonl:1: names a profile none of --profile resolves to",
    ),
]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(change, expected, id=name)
        for name, change, expected in VOTES_REFUSED
    ],
)
def test_a_votes_folder_the_gate_cannot_read_is_refused_by_file_and_line(
    tmp_path: Path, change: Callable[[Path], None], expected: str
) -> None:
    """Each fault is refused by the votes file as the command line spells its folder and the line, never by the line's text, and no record is written."""

    folders = run_folders(tmp_path)
    change(Path(folders[0]))

    code, out, err = ran(argv(tmp_path, folders))

    assert (code, out, err[-1], (tmp_path / "out").exists()) == (
        2,
        [],
        USAGE + expected.format(run=folders[0]),
        False,
    )


def test_a_judge_or_profile_given_twice_and_a_bad_cell_are_each_one_usage_line(
    tmp_path: Path,
) -> None:
    """A judge named twice, --judges given twice, a profile given twice and a labels cell outside its values are each one usage line by the flag and the kind."""

    folders = run_folders(tmp_path)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        LABELS.read_text(encoding="utf-8").replace("r05,no,no", "r05,maybe,no"),
        encoding="utf-8",
    )
    lines = [
        argv(tmp_path, folders, judges=("judge-1", "judge-1")),
        argv(tmp_path, folders, "--judges", f"{GROUP}:judge-2"),
        argv(tmp_path, folders, profiles=(PROFILE_FILES[0], PROFILE_FILES[0])),
        argv(tmp_path, folders, labels=labels),
    ]

    outcomes = [ran(line) for line in lines]

    assert [(code, out, err[-1]) for code, out, err in outcomes] == [
        (2, [], USAGE + f"--judges: {GROUP}:judge-1 named twice"),
        (
            2,
            [],
            USAGE + "--judges is given twice: name every model once after one --judges",
        ),
        (2, [], USAGE + "--profile: file 1 and file 2 resolve to one profile"),
        (2, [], USAGE + "--labels: line 6: column 2: a cell outside yes, no and na"),
    ]
    assert not (tmp_path / "out").exists()


def with_part_linked_to_itself(out: Path) -> None:
    """The part file's name taken by a link that leads to itself, which no user, root included, can open."""

    part = out / f"{GATE_FILE}.part"
    part.symlink_to(part.name)


def with_part_a_folder(out: Path) -> None:
    """The part file's name taken by a folder."""

    (out / f"{GATE_FILE}.part").mkdir()


def with_record_a_folder(out: Path) -> None:
    """The record's name taken by a folder, which the part file cannot replace."""

    (out / GATE_FILE).mkdir()


@pytest.mark.parametrize(
    ("change", "failed", "kind"),
    [
        pytest.param(
            with_part_linked_to_itself,
            f"{GATE_FILE}.part",
            "Too many levels of symbolic links",
            id="part linked to itself",
        ),
        pytest.param(
            with_part_a_folder,
            f"{GATE_FILE}.part",
            "Is a directory",
            id="part a folder",
        ),
        pytest.param(
            with_record_a_folder, GATE_FILE, "Is a directory", id="record a folder"
        ),
    ],
)
def test_a_write_that_fails_names_whichever_file_failed_by_the_out_spelling(
    tmp_path: Path, change: Callable[[Path], None], failed: str, kind: str
) -> None:
    """A failed write once named the record when the part file was the one in the way: the line names whichever of the two failed, the part file or the record, by --out's spelling and the errno's kind, exit 1, after every input was read."""

    folders = run_folders(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    change(out)

    code, stdout, err = ran(argv(tmp_path, folders))

    assert (code, stdout, err) == (
        1,
        [],
        [
            "6 skim pair(s) left out over the profiles: no reader preference in the skim cells",
            f"calibrate: {out}/{failed}: {kind}",
        ],
    )


def test_every_vote_the_example_writes_reads_back_as_a_vote(tmp_path: Path) -> None:
    """The run folders the tests write are votes.jsonl files grade could have published: every line reads back under the votes contract, so the command's tests exercise the real shape."""

    folders = run_folders(tmp_path)

    read = [
        Vote.model_validate_json(line)
        for folder in folders
        for line in (Path(folder) / "votes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert len(read) == 3 * (144 + 126 + 126)


def test_the_record_names_the_pass_line_and_the_scoring_version(tmp_path: Path) -> None:
    """The pass line is part of the calibration key: the record names it and the scoring version that carries it, so a score under another is a read of a stale gate."""

    folders = run_folders(tmp_path)

    ran(argv(tmp_path, folders))
    document = json.loads((tmp_path / "out" / GATE_FILE).read_text(encoding="utf-8"))

    assert (document["pass_line"], document["scoring_version"]) == (
        PASS_LINES,
        SCORING_VERSION,
    )


@pytest.mark.parametrize("flag", ["--votes", "--replies"])
def test_a_folder_the_system_refuses_to_see_is_refused_by_flag_and_errno_kind(
    tmp_path: Path, flag: str
) -> None:
    """The folder flags probe as the file flag does: the flag and the errno's kind, exit 2.

    A folder name the system refuses, an inaccessible parent or one too long, once escaped
    --votes and --replies as a traceback printing the path, where --labels refused by kind.
    """

    folders = run_folders(tmp_path)
    too_long = str(tmp_path / ("x" * 300))
    line = argv(tmp_path, folders)
    at = line.index(flag) + 1
    line[at] = too_long

    code, out, err = ran(line)

    assert (code, out, err[-1]) == (
        2,
        [],
        USAGE + f"argument {flag}: File name too long",
    )


def test_a_profile_given_from_a_linked_folder_is_named_from_the_typed_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From a working directory that is a link to the profile folder, a bare guide.yaml once printed the physical folder's name: the verdict line names the profile from the path as typed, as grade names its profile."""

    physical = tmp_path / "real" / "profiles" / "tier" / "physical"
    physical.mkdir(parents=True)
    for name in ("base.yaml", "guide.yaml"):
        shutil.copy(GUIDE.parent / name, physical / name)
    link = tmp_path / "link"
    link.symlink_to(physical)
    folders = run_folders(tmp_path)
    monkeypatch.chdir(link)

    code, out, err = ran(
        argv(tmp_path, folders, profiles=(Path("guide.yaml"), CONTROL, NEUTRAL))
    )

    assert (code, out[:3], err) == (
        0,
        [
            "baselines/neutral: greyed: check line 0 8/10",
            "example/control: calibrated",
            "guide: calibrated",
        ],
        [
            "6 skim pair(s) left out over the profiles: no reader preference in the skim cells",
        ],
    )


def test_a_repeated_votes_or_profile_flag_is_refused_rather_than_replacing_the_earlier_values(
    tmp_path: Path,
) -> None:
    """A second --votes or --profile once replaced the first in silence, one run lost and exit 0 with incomplete results: each is refused by the flag and the kind."""

    folders = run_folders(tmp_path)
    lines = [
        argv(tmp_path, folders[:1], "--votes", *folders[1:]),
        argv(tmp_path, folders, "--profile", str(GUIDE)),
    ]

    outcomes = [ran(line) for line in lines]

    assert [(code, err[-1]) for code, _, err in outcomes] == [
        (2, USAGE + "--votes is given twice: give every value once after one --votes"),
        (
            2,
            USAGE
            + "--profile is given twice: give every value once after one --profile",
        ),
    ]


def test_an_identical_pairs_run_in_codex_shape_exits_0_with_the_pair_counted(
    tmp_path: Path,
) -> None:
    """A run over an identical pair in the grader's own shape exits 0 with the pair counted.

    Skim over the same reply as A and as B first, then facts, then the checklist, under one
    judge, once exited 2 on the second skim order.
    """

    folders = run_folders(tmp_path)
    replies = stored_replies()
    reply = replies.by_id["r01"]
    votes = run_votes("judge-1", GUIDE_NAMED, reply, replies, "image", PRODUCTION)
    skim = [
        one.model_copy(
            update={
                "asked": one.asked.model_copy(update={"replies": [reply.text_hash] * 2})
            }
        )
        for one in votes
        if one.asked.grader == "skim"
    ]
    facts = [one for one in votes if one.asked.grader == "facts"]
    checks = [one for one in votes if one.asked.grader == "checklist"]
    (Path(folders[0]) / "votes.jsonl").write_text(
        "".join(one.model_dump_json() + "\n" for one in [*skim, *facts, *checks]),
        encoding="utf-8",
    )

    code, _, err = ran(argv(tmp_path, folders))
    record = GateRecord.model_validate_json((tmp_path / "out" / GATE_FILE).read_bytes())

    assert (code, err, [gate.skim.left_out.identical for gate in record.profiles]) == (
        0,
        [
            "2 labeled row(s) with no current vote, counted as disagreeing",
            "1 skim pair(s) left out over the profiles: the two replies are one text",
            "6 skim pair(s) left out over the profiles: no reader preference in the skim cells",
        ],
        [0, 0, 1],
    )


@pytest.mark.parametrize(
    ("file", "code", "last"),
    [
        pytest.param(
            "Neutral.yaml",
            2,
            USAGE + "argument --profile: not a rule name",
            id="an uppercase spelling",
        ),
        pytest.param(
            "neutral.yaml",
            0,
            f"gate record in {{out}}/{GATE_FILE}",
            id="an ordinary spelling",
        ),
    ],
)
def test_a_profile_name_outside_the_rule_name_shape_is_refused_at_the_flag(
    tmp_path: Path, file: str, code: int, last: str
) -> None:
    """A profile file grade accepts under an uppercase spelling once ended the gate in a traceback when the record took its name.

    The bounded name is held at the flag, refused by flag and kind before any record, and an ordinary spelling runs to the record.
    """

    folder = tmp_path / "profiles" / "tier" / "baselines"
    folder.mkdir(parents=True)
    shutil.copy(NEUTRAL, folder / file)
    folders = run_folders(tmp_path)

    found, out, err = ran(
        argv(tmp_path, folders, profiles=(GUIDE, CONTROL, folder / file))
    )

    assert (found, (out or err)[-1]) == (code, last.format(out=tmp_path / "out"))


def test_the_repository_file_the_reader_refuses_ends_at_the_parser_by_flag_and_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --questions the command reads prompts/graders.yaml; a file the reader refuses ends the command at the parser, exit 2, by the flag it stands in for and the reader's kind."""

    def refused(*given: object) -> object:
        del given
        raise FileRefusalError("the newest set is no mapping")

    monkeypatch.setattr(grader_questions, "shipped", refused)
    line = argv(tmp_path, run_folders(tmp_path))

    code, out, err = ran(line)

    assert (code, out, err[-1]) == (
        2,
        [],
        USAGE + "--questions: the newest set is no mapping",
    )

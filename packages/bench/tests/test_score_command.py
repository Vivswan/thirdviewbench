"""The score command: score.yaml under --out byte for byte as pinned, the same bytes from two runs, one score per tier word, the private run packed, the flags' rules, the refusals by place and kind, and no path, reply or stored value on any line."""

import errno
import io
import json
import os
import shutil
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from helpers.endpoint import GROUP
from helpers.score import EXPECTED, TIER_SHA256

from thirdviewbench import cli
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import TIER_NAMES
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.contracts.votes import MODALITIES
from thirdviewbench.readers.strict_yaml import loaded_yaml, parsed
from thirdviewbench.score import cli as score_cli
from thirdviewbench.score.rank import SCORE_FILE
from thirdviewbench.workers import PACKAGE

JUDGES = [f"{GROUP}:judge-{number}" for number in (1, 2, 3)]

# A value that must appear on no line: the text of a reply the generations hold.
REPLY_TEXT = "the list, one per line"

# The pack's hand-written example run under tests/data, over the public tier until a test moves it.
PACK_RUN = PACKAGE / "tests" / "data" / "pack" / "run"

# A word outside the contract's tiers, as an operator might type one.
OTHER_WORD = "unlisted"


def all_runs(root: Path) -> list[str]:
    """The three composed run folders under `root`, as --runs takes them."""

    return [
        str(root / name) for name in ("agentic-named", "agentic-rules", "chat-named")
    ]


def argv(
    root: Path,
    out: Path,
    *flags: str,
    runs: list[str] | None = None,
    tier: str = "public",
) -> list[str]:
    """The command line over the composed runs under `root`, the three judges, `out` and the tier's word, with `flags` appended."""

    return [
        "score",
        "--runs",
        *(all_runs(root) if runs is None else runs),
        "--judges",
        *JUDGES,
        "--out",
        str(out),
        "--tier",
        tier,
        *flags,
    ]


def a_private_run(tmp_path: Path, score: Path) -> Path:
    """A copy of the pack's example run under tmp_path, work/runs/example, its plan's tier the private tier's folder in plan.json and in counts.json's copy of the plan, and `score` beside its records as the score command left it."""

    run = tmp_path / "work" / "runs" / "example"
    shutil.copytree(PACK_RUN, run)
    for name in ("plan.json", "counts.json"):
        path = run / name
        document = json.loads(path.read_text(encoding="utf-8"))
        plan = document if name == "plan.json" else document["plan"]
        plan["tier"] = "data/private"
        path.write_text(json.dumps(document), encoding="utf-8")
    shutil.copy(score, run / SCORE_FILE)

    return run


def one_line(help_text: str) -> str:
    """The help text as one line, so a sentence reads whole however argparse wrapped it."""

    return " ".join(help_text.split())


def ran(line: list[str]) -> tuple[int, str, str]:
    """The command as its line runs it, in this process: the exit code, stdout and stderr."""

    out, err = io.StringIO(), io.StringIO()
    code = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            args = build_parser().parse_args(line)
            args.run(args)
        except SystemExit as exited:
            code = exited.code if isinstance(exited.code, int) else 1
            if not isinstance(exited.code, int) and exited.code is not None:
                print(exited.code, file=err)

    return code, out.getvalue(), err.getvalue()


def last_line(text: str) -> str:
    """The last line of what the command printed."""

    return text.rstrip("\n").rsplit("\n", 1)[-1]


def test_the_command_writes_the_pinned_score_file_byte_for_byte(
    tmp_path: Path, score_runs: Path
) -> None:
    """The scoring and its pin drift apart silently: over the committed runs, the three judges and the default seed, score.yaml is the pinned file to the byte, parses under its contract, and the stdout line counts the scores by --out's spelling."""

    out = tmp_path / "scored"

    code, stdout, stderr = ran(argv(score_runs, out))

    assert (code, stderr) == (0, "")
    assert stdout == f"5 score(s) in {out}/{SCORE_FILE}\n"
    assert (out / SCORE_FILE).read_bytes() == EXPECTED.read_bytes()
    assert isinstance(parsed(out / SCORE_FILE, ScoreFile), ScoreFile)


def test_the_same_inputs_give_the_same_bytes_twice(
    tmp_path: Path, score_runs: Path
) -> None:
    """Two runs into two folders write identical files: the contract's field order, the seed fixed, the resampling in one order."""

    first, second = tmp_path / "first", tmp_path / "second"

    assert ran(argv(score_runs, first))[0] == 0
    assert ran(argv(score_runs, second))[0] == 0
    assert (first / SCORE_FILE).read_bytes() == (second / SCORE_FILE).read_bytes()


def test_the_runs_order_does_not_change_the_file(
    tmp_path: Path, score_runs: Path
) -> None:
    """The runs are scored in setting and profile order whatever --runs' order, so the resampling and the file do not follow the operator's spelling of the list."""

    out = tmp_path / "reversed"

    assert ran(argv(score_runs, out, runs=list(reversed(all_runs(score_runs)))))[0] == 0
    assert (out / SCORE_FILE).read_bytes() == EXPECTED.read_bytes()


@pytest.mark.parametrize("tier", TIER_NAMES)
def test_one_score_per_tier_word_ranks_every_tier_but_the_personal(
    tmp_path: Path, score_runs: Path, tier: str
) -> None:
    """Every word of the tuple scores: the file names the tier by the word, its scores and headline are the public file's, and so are its ranks for every tier but the personal, whose file holds no ranks key.

    A private run once had no word to score under. A ranked file is the pinned public one with
    its tier line renamed, byte for byte; the personal file is not, its ranks gone, so no
    personal row stands beside another tier's.
    """

    out = tmp_path / tier

    assert ran(argv(score_runs, out, tier=tier))[0] == 0
    file = parsed(out / SCORE_FILE, ScoreFile)
    public = parsed(EXPECTED, ScoreFile)
    written = (out / SCORE_FILE).read_bytes()
    document = loaded_yaml(written)
    renamed = EXPECTED.read_bytes().replace(
        b"tier: public\n", f"tier: {tier}\n".encode(), 1
    )

    assert (file.tier, file.scores, file.headline) == (
        tier,
        public.scores,
        public.headline,
    )
    assert file.ranks == (None if tier == "personal" else public.ranks)
    assert isinstance(document, dict)
    assert ("ranks" in document) == (file.ranks is not None)
    assert (written == renamed) == (file.ranks is not None)


@pytest.mark.parametrize(
    ("flag", "choices", "value"),
    [
        ("--tier", TIER_NAMES, OTHER_WORD),
        ("--tier", TIER_NAMES, f"{OTHER_WORD} (choose from {OTHER_WORD}"),
        ("--modality", MODALITIES, f"{OTHER_WORD} (choose from {OTHER_WORD}"),
    ],
    ids=[
        "tier-word",
        "tier-word-with-the-delimiter",
        "modality-word-with-the-delimiter",
    ],
)
def test_a_word_outside_a_flags_choices_is_refused_by_the_choices_alone(
    tmp_path: Path, score_runs: Path, flag: str, choices: tuple[str, ...], value: str
) -> None:
    """--tier takes the contract's words alone, argparse's choices from the one tuple, as --modality takes its two: another word is the flag's usage error, exit 2, naming the choices and never the word typed, before any run is read or anything written.

    A value carrying argparse's own ` (choose from` once left its tail on the line: the cut
    reaches the last delimiter, argparse's, so the choices alone remain.
    """

    out = tmp_path / "out"

    code, stdout, stderr = ran(argv(score_runs, out, flag, value))

    listed = ", ".join(f"'{name}'" for name in choices)
    assert (code, stdout) == (2, "")
    assert last_line(stderr) == (
        f"thirdviewbench score: error: argument {flag}: invalid choice (choose from {listed})"
    )
    assert OTHER_WORD not in stderr
    assert not out.exists()


def test_a_private_run_scores_and_packs_end_to_end(
    tmp_path: Path, score_runs: Path
) -> None:
    """Scored under --tier private, the file names the private tier, keeps its ranks, and packs beside the example run, the archive's score.yaml the scored bytes themselves.

    A scored private run once stopped at the pack, `score.yaml: tier: differs from the run's`,
    the score command offering no private word.
    """

    scored = tmp_path / "scored"
    assert ran(argv(score_runs, scored, tier="private"))[0] == 0
    run = a_private_run(tmp_path, scored / SCORE_FILE)
    out = tmp_path / "runs"

    code, stdout, stderr = ran(["pack", "run", "--run", str(run), "--out", str(out)])
    archive = out / "private" / "example"
    assert (code, stderr) == (0, "")
    assert sorted(path.name for path in archive.iterdir()) == [
        "generations.parquet",
        "run.yaml",
        SCORE_FILE,
        "votes.parquet",
    ]
    assert (archive / SCORE_FILE).read_bytes() == (scored / SCORE_FILE).read_bytes()
    assert (archive / "run.yaml").read_bytes().startswith(b"tier: private\n")
    assert f"{out}/private/example/{SCORE_FILE}" in stdout.splitlines()


def test_the_tier_flags_words_come_from_the_contracts_tuple(
    monkeypatch: pytest.MonkeyPatch, score_runs: Path, tmp_path: Path
) -> None:
    """The flag's choices, metavar and help sentence read the contract's tuple, never a list typed in the command: a fourth word added to the tuple in memory appears in the help in both places, and the flag takes it.

    So a tier added tomorrow reaches the command by construction, with no change there.
    """

    _, before, _ = ran(["score", "--help"])
    monkeypatch.setattr(score_cli, "TIER_NAMES", (*TIER_NAMES, "fourth"))
    _, after, _ = ran(["score", "--help"])
    taken = build_parser().parse_args(argv(score_runs, tmp_path / "out", tier="fourth"))

    words, listed = "|".join(TIER_NAMES), ", ".join(TIER_NAMES)
    assert f"--tier {words} " in one_line(before)
    assert f"one of {listed}," in one_line(before) and "fourth" not in before
    assert f"--tier {words}|fourth " in one_line(after)
    assert f"one of {listed}, fourth," in one_line(after)
    assert taken.tier == "fourth"


def test_the_seed_flag_is_recorded_and_moves_the_intervals_alone(
    tmp_path: Path, score_runs: Path
) -> None:
    """Another seed writes its own seed and may move the intervals, every score and rank order staying."""

    out = tmp_path / "seeded"

    assert ran(argv(score_runs, out, "--seed", "7"))[0] == 0
    file = parsed(out / SCORE_FILE, ScoreFile)
    public = parsed(EXPECTED, ScoreFile)

    assert (file.seed, public.seed) == (7, 20261229)
    assert [score.score for score in file.scores] == [
        score.score for score in public.scores
    ]
    assert file.ranks is not None and public.ranks is not None
    assert [
        [ranked.model for ranked in bucket.models] for bucket in file.ranks["image"]
    ] == [
        [ranked.model for ranked in bucket.models] for bucket in public.ranks["image"]
    ]


def test_a_second_modality_named_without_its_votes_is_refused_by_the_cell(
    tmp_path: Path, score_runs: Path
) -> None:
    """--modality image text over a file of image votes alone: the first cell's first judge has no text vote, said by the cell's line and the judge's place, exit 1."""

    code, _, stderr = ran(
        argv(score_runs, tmp_path / "out", "--modality", "image", "text")
    )

    assert code == 1
    assert last_line(stderr) == (
        f"score: {all_runs(score_runs)[0]}: cells.jsonl:1: judge 1 of --judges: no winner vote with the sample as reply A under text"
    )


def test_an_output_already_there_is_refused_before_any_read(
    tmp_path: Path, score_runs: Path
) -> None:
    """A scoring run publishes once: a score.yaml under --out is the command's usage error, exit 2, by --out's spelling."""

    out = tmp_path / "taken"
    out.mkdir()
    (out / SCORE_FILE).write_text("scoring_version: old\n", encoding="utf-8")

    code, _, stderr = ran(argv(score_runs, out))

    assert code == 2
    assert last_line(stderr) == (
        f"thirdviewbench score: error: --out: {out}/{SCORE_FILE} is already there: a scoring run publishes once; another run is a new --out"
    )


def test_a_judge_named_twice_is_refused_at_the_flag(
    tmp_path: Path, score_runs: Path
) -> None:
    """A judge named again would count twice in every majority: the flag's usage error, exit 2, in the judges' own words."""

    line = argv(score_runs, tmp_path / "out")
    line.insert(line.index("--out"), JUDGES[0])

    code, _, stderr = ran(line)

    assert code == 2
    assert last_line(stderr) == (
        f"thirdviewbench score: error: --judges: {JUDGES[0]} named twice"
    )


def test_a_run_folder_missing_its_votes_is_refused_by_the_run_as_given(
    tmp_path: Path, score_runs: Path
) -> None:
    """The run is named as --runs spelled it, the file by name, the kind missing: one line, exit 1, no resolved path."""

    copy = tmp_path / "runs" / "agentic-named"
    shutil.copytree(score_runs / "agentic-named", copy)
    (copy / "votes.jsonl").unlink()
    spelled = f"{tmp_path}/runs/agentic-named/"

    code, stdout, stderr = ran(
        argv(score_runs, tmp_path / "out", runs=[spelled, all_runs(score_runs)[1]])
    )

    assert (code, stdout) == (1, "")
    assert last_line(stderr) == f"score: {spelled}: votes.jsonl: missing"
    assert not (tmp_path / "out").exists()


def test_runs_of_another_tier_file_are_refused_by_their_places(
    tmp_path: Path, score_runs: Path
) -> None:
    """Two runs that read another tier.yaml are said by their positions among --runs, never by the file's hash."""

    copy = tmp_path / "runs" / "agentic-rules"
    shutil.copytree(score_runs / "agentic-rules", copy)
    plan = copy / "plan.json"
    plan.write_text(
        plan.read_text(encoding="utf-8").replace(TIER_SHA256, "4" * 64),
        encoding="utf-8",
    )

    code, _, stderr = ran(
        argv(score_runs, tmp_path / "out", runs=[all_runs(score_runs)[0], str(copy)])
    )

    assert code == 1
    assert (
        last_line(stderr) == "score: --runs: run 2 of 2: another tier file than run 1"
    )
    assert "4" * 64 not in stderr


@pytest.mark.parametrize(
    ("shape", "kind"),
    [("parent-is-a-file", "not a folder"), ("name-too-long", "File name too long")],
)
def test_a_run_folder_the_system_will_not_stat_is_refused_by_kind_with_no_path(
    tmp_path: Path, score_runs: Path, shape: str, kind: str
) -> None:
    """A --runs path the system refuses to stat, root or not, is the flag's usage error by place and kind, exit 2, never a traceback with the path.

    A run folder under a plain file is answered as no folder by pathlib itself; a component
    past the name limit raises through the probing boundary and is said by the errno's words.
    """

    plain = tmp_path / "plain"
    plain.write_text("a file\n", encoding="utf-8")
    under = plain if shape == "parent-is-a-file" else tmp_path / ("a" * 300)

    code, _, stderr = ran(
        argv(score_runs, tmp_path / "out", runs=[str(under / "agentic-named")])
    )

    assert code == 2
    assert last_line(stderr) == f"thirdviewbench score: error: argument --runs: {kind}"
    assert str(tmp_path) not in stderr


def test_a_run_folder_that_is_no_folder_is_refused_at_the_flag(
    tmp_path: Path, score_runs: Path
) -> None:
    """--runs takes folders that are there: a path to nothing is the flag's usage error, exit 2, the path not shown."""

    code, _, stderr = ran(
        argv(score_runs, tmp_path / "out", runs=[str(tmp_path / "nowhere")])
    )

    assert code == 2
    assert (
        last_line(stderr)
        == "thirdviewbench score: error: argument --runs: not a folder"
    )


def test_no_reply_text_and_no_pillar_reaches_the_lines_or_the_file(
    tmp_path: Path, score_runs: Path
) -> None:
    """The replies' text stays in the generations: neither the output nor the file carries it, and no pillar column or flag exists anywhere the command speaks."""

    out = tmp_path / "scored"
    code, stdout, stderr = ran(argv(score_runs, out))
    help_code, help_text, _ = ran(["score", "--help"])
    written = (out / SCORE_FILE).read_text(encoding="utf-8")

    assert (code, help_code) == (0, 0)
    assert REPLY_TEXT not in stdout + stderr + written
    assert "pillar" not in (help_text + written).lower()
    assert (
        "--runs DIR" in help_text
        and f"--tier {'|'.join(TIER_NAMES)}" in help_text
        and "--seed N" in help_text
    )


def long_folder(tmp_path: Path, length: int) -> Path:
    """A folder under tmp_path whose resolved path is `length` characters long, nested in parts under the name limit, made whole."""

    folder = tmp_path.resolve()
    while len(str(folder)) < length:
        room = length - len(str(folder)) - 1
        part = min(200, room)
        if room - part == 1:
            part -= 1
        folder = folder / ("d" * part)
    folder.mkdir(parents=True)

    return folder


@pytest.mark.parametrize("failing", ["a name past the path limit", "a denied stat"])
def test_an_out_whose_score_file_the_system_will_not_stat_ends_the_command_by_its_name_and_the_kind(
    failing: str,
    tmp_path: Path,
    score_runs: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The existing-output probe of score.yaml under --out, a stat the system refuses for a resolved path past the limit or a denial, ends `score` on one line, the command and the errno's words, exit 1.

    Never a traceback with the path: the probe runs before the command's own OS error handler,
    and the seam words what it raises.
    """

    if failing == "a name past the path limit":
        out = long_folder(tmp_path / "zzToken414", 4090)
        words = os.strerror(errno.ENAMETOOLONG)
    else:
        out = tmp_path / "zzToken414"
        out.mkdir()
        stat = Path.stat

        def denied(path: Path, **kwargs: bool) -> os.stat_result:
            if path.name == "score.yaml":
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return stat(path, **kwargs)

        monkeypatch.setattr(Path, "stat", denied)
        words = os.strerror(errno.EACCES)
    monkeypatch.setattr(sys, "argv", ["thirdviewbench", *argv(score_runs, out)])

    with pytest.raises(SystemExit) as ending:
        cli.main()

    captured = capsys.readouterr()
    assert ending.value.code == 1
    assert captured.err.splitlines()[-1] == f"score: {words}"
    assert "zzToken414" not in captured.err and "Traceback" not in captured.err

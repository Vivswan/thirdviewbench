"""The pack's run action over the run folder under tests/data/pack: the archive pinned byte for byte under the tier's folder, the work folder's refusals by place and kind, the leaks by column and kind, and --out's rule.

Every file of the example run is hand-written in the shape the runner and the graders write, with
example names and no recorded session: two generations, a rule's and its baseline's, and two votes
under each modality.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.denial import no_descriptor_left

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import TIER_NAMES
from thirdviewbench.pack.work import read_votes
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "pack"

# The example run's work folder, unscored, and the score file the scored variant adds beside its records: the score command's own pinned example, written by the tier writer, so its canonical emission is itself.
RUN = DATA / "run"
SCORE = PACKAGE / "tests" / "data" / "score" / "score.yaml"

# The archive's files as the pack writes them over the example run, pinned byte for byte.
EXPECTED = DATA / "expected"

# How a refusal of the run action opens, the place and the kind after it.
REFUSED = "pack run: "

# The example run's two generations, by key, and its two votes files in the order the pack finds them.
RULE_KEY = "1a" * 32
BASELINE_KEY = "2b" * 32
IMAGE_VOTES = Path("votes") / "image" / "votes.jsonl"
TEXT_VOTES = Path("votes") / "text" / "votes.jsonl"

# Where the example run's archive sits under --out, the runs root: its tier's folder, then the run's, the work folder's name.
UNDER = Path("public") / "example"


def ran(argv: list[str]) -> None:
    """The command as its line runs it, in this process."""

    args = build_parser().parse_args(argv)
    args.run(args)


def a_run(tmp_path: Path, scored: bool, name: str = "example") -> Path:
    """A copy of the example run under tmp_path, work/runs/<name>, with the score file beside its records when `scored`."""

    run = tmp_path / "work" / "runs" / name
    shutil.copytree(RUN, run)
    if scored:
        shutil.copy(SCORE, run / "score.yaml")

    return run


def files_under(folder: Path) -> dict[str, bytes]:
    """Every file under `folder` by its path from it with its bytes, so a test asserts the whole folder."""

    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def expected_files(scored: bool) -> dict[str, bytes]:
    """The archive over the example run, by file: run.yaml and the two tables as pinned, and score.yaml when scored, the writer's emission of the parsed record, which for the tool-written example is the input's own bytes."""

    files = {
        name: (EXPECTED / name).read_bytes()
        for name in ("run.yaml", "generations.parquet", "votes.parquet")
    }
    if scored:
        files["score.yaml"] = SCORE.read_bytes()

    return files


def expected_archive(scored: bool, under: Path = UNDER) -> dict[str, bytes]:
    """The runs root after the example run packs, by path from it: the archive's files under `under`, the tier's folder and the run's, and nothing else."""

    return {str(under / name): data for name, data in expected_files(scored).items()}


def refused(argv: list[str]) -> str:
    """The one line the command ends on, exit 1."""

    with pytest.raises(SystemExit) as stopped:
        ran(argv)

    assert stopped.value.code not in (0, 2)

    return str(stopped.value)


@pytest.mark.parametrize("scored", [False, True], ids=["unscored", "scored"])
def test_the_example_run_packs_to_the_pinned_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], scored: bool
) -> None:
    """The archive drifts silently with any change to the writer: over the example run --out holds the pinned run.yaml, generations.parquet and votes.parquet at public/example and nothing else, and each file written is printed under --out as typed.

    score.yaml is the tier writer's emission of the parsed score record when the run is scored, and absent when it is not.
    """

    run = a_run(tmp_path, scored)
    out = tmp_path / "runs"

    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    assert files_under(out) == expected_archive(scored)
    order = [
        "run.yaml",
        *(["score.yaml"] if scored else []),
        "generations.parquet",
        "votes.parquet",
    ]
    assert capsys.readouterr().out == "".join(
        f"{out}/{UNDER}/{name}\n" for name in order
    )


@pytest.mark.parametrize("tier", TIER_NAMES)
def test_a_run_of_each_tier_packs_under_its_tiers_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tier: str
) -> None:
    """A personal-tier run was once refused outright, and the archive once sat flat under --out: a run of every tier in the contract's list packs under the tier's own folder, run.yaml naming the tier, the rest the pinned bytes.

    The folder names come from the contract's tuple, the one source the data folder's tiers are declared in.
    """

    run = a_run(tmp_path, scored=False)
    with_tier(run, f"data/{tier}")
    out = tmp_path / "runs"

    ran(
        [
            "pack",
            "run",
            "--run",
            str(run),
            "--out",
            str(out),
        ]
    )

    expected = expected_archive(scored=False, under=Path(tier) / "example")
    pinned = expected[f"{tier}/example/run.yaml"]
    assert pinned.startswith(b"tier: public\n")
    expected[f"{tier}/example/run.yaml"] = pinned.replace(
        b"tier: public\n", f"tier: {tier}\n".encode(), 1
    )
    assert files_under(out) == expected
    assert capsys.readouterr().out.startswith(f"{out}/{tier}/example/run.yaml\n")


def test_a_scored_private_run_packs_under_the_private_folder(tmp_path: Path) -> None:
    """A scored private-tier run was once refused, the score contract naming no private tier: under one tier type its score.yaml naming the private tier packs beside the archive under the private tier's folder.

    The score file is the pinned public one with its tier line renamed, so its emission is itself.
    """

    run = a_run(tmp_path, scored=True)
    with_tier(run, "data/private")
    score = (run / "score.yaml").read_bytes()
    assert score.count(b"tier: public\n") == 1
    score = score.replace(b"tier: public\n", b"tier: private\n", 1)
    (run / "score.yaml").write_bytes(score)
    out = tmp_path / "runs"

    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    expected = expected_archive(scored=True, under=Path("private") / "example")
    expected["private/example/score.yaml"] = score
    expected["private/example/run.yaml"] = expected["private/example/run.yaml"].replace(
        b"tier: public\n", b"tier: private\n", 1
    )
    assert files_under(out) == expected


@pytest.mark.parametrize(
    "name",
    ["Example Run", "x" * 65],
    ids=["a-space-and-a-capital", "sixty-five-characters"],
)
def test_a_work_folder_whose_name_is_no_run_id_is_refused_by_the_flag(
    tmp_path: Path, name: str
) -> None:
    """The run's id is the work folder's name as typed, under the folder-name grammar: a name outside it ends the pack on the flag and the kind, the name in no line, with nothing under --out."""

    run = a_run(tmp_path, scored=False, name=name)
    out = tmp_path / "runs"

    line = refused(["pack", "run", "--run", str(run), "--out", str(out)])

    assert line == f"{REFUSED}--run: the folder's name is no run id"
    assert not out.exists()


def test_a_work_folder_typed_as_the_working_folder_has_no_name_and_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--run . names no folder as typed, and the resolved name is never read in its place: the pack refuses by the flag, so no resolved path reaches a line or the layout."""

    run = a_run(tmp_path, scored=False)
    out = tmp_path / "runs"
    monkeypatch.chdir(run)

    line = refused(["pack", "run", "--run", ".", "--out", str(out)])

    assert line == f"{REFUSED}--run: the folder's name is no run id"
    assert not out.exists()


def test_a_uuid_named_work_folder_packs_under_its_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A uuid is a figure the house lets a line carry, and the common run name: it fits the id's form, so the archive sits under it and the lines name it."""

    name = "0d1e2f3a-4b5c-4d6e-8f90-a1b2c3d4e5f6"
    run = a_run(tmp_path, scored=False, name=name)
    out = tmp_path / "runs"

    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    assert files_under(out) == expected_archive(
        scored=False, under=Path("public") / name
    )
    assert capsys.readouterr().out.startswith(f"{out}/public/{name}/run.yaml\n")


@pytest.mark.parametrize(
    "reply",
    [
        "test_a.py\ntest_b.py\nsee https://docs.example.com/testing/layout",
        "see https://example.com\u2014here",
        "see https://example.com\u201dhere",
        "see https://b\u00fccher.example.com/",
    ],
    ids=[
        "a-public-page",
        "a-public-page-before-an-em-dash-and-a-word",
        "a-public-page-before-a-right-quotation-mark-and-a-word",
        "an-internationalized-public-page",
    ],
)
def test_a_reply_citing_a_public_page_packs(reply: str, tmp_path: Path) -> None:
    """A plain public URL in a reply is the model's own words: the pack takes it, and refuses the secret- and place-carrying shapes alone.

    A word glued to the URL by an em dash or a right quotation mark is no part of its host, and an
    internationalized public name is one host; a URL
    outside the URL form is refused by its kind below, never by its text.
    """

    run = a_run(tmp_path, scored=False)
    with_reply(run, reply)
    out = tmp_path / "runs"

    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    assert sorted(files_under(out)) == sorted(expected_archive(scored=False))


def test_a_vote_folder_that_cannot_be_listed_refuses_the_pack_by_its_position(
    tmp_path: Path,
) -> None:
    """A listing failure under votes/ once dropped its rows silently, 4 votes packing as 2: the walk refuses by the folder's position among those walked and the errno's words, never the folder's name.

    The denial is the process's descriptor limit at zero around the walk, which the system refuses
    for root too, so the first folder listed, votes/ itself, is the one named.
    """

    run = a_run(tmp_path, scored=False)

    with no_descriptor_left(), pytest.raises(OSError) as denied:
        read_votes(run)

    assert str(denied.value) == "votes: folder 1: Too many open files"


def test_the_contexts_and_the_renders_are_never_read_and_never_leave_the_work_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A work folder with contexts no reader could parse and renders beside the votes packs all the same, and the archive holds the four files alone: nothing of either is read or copied."""

    run = a_run(tmp_path, scored=True)
    (run / "contexts").mkdir()
    (run / "contexts" / ("c1" * 32 + ".json")).write_bytes(b"not json")
    (run / "votes" / "image" / "renders").mkdir()
    (run / "votes" / "image" / "renders" / "first.png").write_bytes(b"\x89PNG")
    (run / "votes" / "image" / "answers.jsonl").write_text("{\n", encoding="utf-8")
    out = tmp_path / "runs"

    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    assert files_under(out) == expected_archive(scored=True)
    assert capsys.readouterr().out.count("\n") == 4


def test_the_archives_score_is_the_emission_of_the_parsed_record_never_the_bytes(
    tmp_path: Path,
) -> None:
    """A comment appended to the work folder's score.yaml once reached the archive through a byte copy: the archive's score.yaml is the tier writer's emission of the parsed record, so the comment is not in it.

    For a tool-written score the emission is the file itself.
    """

    run = a_run(tmp_path, scored=True)
    with (run / "score.yaml").open("a", encoding="utf-8") as file:
        file.write("# source /opt/models/example-judge\n")
    out = tmp_path / "runs"

    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    assert (out / UNDER / "score.yaml").read_bytes() == SCORE.read_bytes()


def test_packing_again_into_the_archive_writes_the_same_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rerun into a folder holding the archive is taken, and two packs of one run are byte-identical: no timestamp and no order of the packing enters a file."""

    run = a_run(tmp_path, scored=True)
    out = tmp_path / "runs"
    argv = ["pack", "run", "--run", str(run), "--out", str(out)]

    ran(argv)
    first = files_under(out)
    ran(argv)

    assert files_under(out) == first == expected_archive(scored=True)
    assert capsys.readouterr().out.count("\n") == 2 * len(first)


def missing(run: Path) -> None:
    """plan.json gone."""

    (run / "plan.json").unlink()


def not_json(run: Path) -> None:
    """plan.json holding no JSON."""

    (run / "plan.json").write_bytes(b"{\n")


def outside_the_contract(run: Path) -> None:
    """plan.json with its seed written as text."""

    path = run / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan["seed"] = "seven"
    path.write_text(json.dumps(plan), encoding="utf-8")


def another_plan(run: Path) -> None:
    """counts.json carrying another plan, its seed changed."""

    path = run / "counts.json"
    counts = json.loads(path.read_text(encoding="utf-8"))
    counts["plan"]["seed"] = 8
    path.write_text(json.dumps(counts), encoding="utf-8")


def other_trajectories(run: Path) -> None:
    """trajectories.json naming a trajectory the plan did not select."""

    path = run / "trajectories.json"
    trajectories = json.loads(path.read_text(encoding="utf-8"))
    trajectories["trajectories"][0]["session"] = (
        "example-agent/0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
    )
    path.write_text(json.dumps(trajectories), encoding="utf-8")


def score_a_folder(run: Path) -> None:
    """A folder where score.yaml would be."""

    (run / "score.yaml").mkdir()


def with_tier(run: Path, tier: str) -> None:
    """The plan's tier, in plan.json and in counts.json's copy of the plan, set to `tier`."""

    for name in ("plan.json", "counts.json"):
        path = run / name
        document = json.loads(path.read_text(encoding="utf-8"))
        plan = document if name == "plan.json" else document["plan"]
        plan["tier"] = tier
        path.write_text(json.dumps(document), encoding="utf-8")


def a_tier_of_unknown_kind(run: Path) -> None:
    """A plan whose tier folder is named none of public, private or personal."""

    with_tier(run, "tests/data/run/store/data/tier")


def generations_gone(run: Path) -> None:
    """No generations folder."""

    shutil.rmtree(run / "generations")


def generations_empty(run: Path) -> None:
    """A generations folder with nothing in it."""

    shutil.rmtree(run / "generations")
    (run / "generations").mkdir()


def a_stray_entry(run: Path) -> None:
    """A file under generations/ that is no generation's, sorting first."""

    (run / "generations" / "0-notes.txt").write_text("left here\n", encoding="utf-8")


def a_stray_entry_with_a_newline(run: Path) -> None:
    """A file under generations/ named by a key with a line feed before its suffix, which a `$` anchor would take for a key and the refusal would then echo across two lines."""

    (run / "generations" / ("0" * 64 + "\n.json")).write_text("{}", encoding="utf-8")


def a_generation_outside_the_contract(run: Path) -> None:
    """The rule generation with its calls below zero."""

    path = run / "generations" / f"{RULE_KEY}.json"
    generation = json.loads(path.read_text(encoding="utf-8"))
    generation["calls"] = -1
    path.write_text(json.dumps(generation), encoding="utf-8")


def a_generation_under_another_key(run: Path) -> None:
    """The baseline generation's file renamed to a key it does not carry."""

    (run / "generations" / f"{BASELINE_KEY}.json").rename(
        run / "generations" / f"{'3c' * 32}.json"
    )


def votes_gone(run: Path) -> None:
    """No votes folder."""

    shutil.rmtree(run / "votes")


def votes_without_a_file(run: Path) -> None:
    """A votes folder whose grader folders hold no votes.jsonl."""

    (run / IMAGE_VOTES).unlink()
    (run / TEXT_VOTES).unlink()


def a_vote_outside_the_contract(run: Path) -> None:
    """The second vote of the first file under a modality the contract does not know."""

    path = run / IMAGE_VOTES
    lines = path.read_text(encoding="utf-8").splitlines()
    vote = json.loads(lines[1])
    vote["modality"] = "audio"
    lines[1] = json.dumps(vote)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def a_vote_that_is_no_json(run: Path) -> None:
    """A cut line at the end of the second file."""

    path = run / TEXT_VOTES
    path.write_bytes(path.read_bytes() + b'{"asked": \n')


def with_reply(run: Path, reply: str) -> None:
    """The rule generation's reply set to `reply`."""

    path = run / "generations" / f"{RULE_KEY}.json"
    generation = json.loads(path.read_text(encoding="utf-8"))
    generation["reply"] = reply
    path.write_text(json.dumps(generation), encoding="utf-8")


def a_reply_with_a_private_host(run: Path) -> None:
    """The rule generation's reply naming a loopback server."""

    with_reply(run, "test_a.py\ntest_b.py\nserved at http://localhost:8000/health")


def a_reply_with_a_url_outside_the_url_form(run: Path) -> None:
    """The rule generation's reply naming a URL whose percent-decoded host holds a control character: no host form fits it, and the pack refuses it fail closed, by its kind."""

    with_reply(run, "test_a.py\ntest_b.py\nsee http://%00example.com/")


def a_reply_with_a_file_url(run: Path) -> None:
    """The rule generation's reply naming a file URL."""

    with_reply(run, "test_a.py\ntest_b.py\nsee file:///srv/notes/tests.md")


def a_reply_with_a_path(run: Path) -> None:
    """The rule generation's reply naming an absolute path."""

    with_reply(run, "test_a.py\ntest_b.py\nkept under /opt/example/project/tests")


def with_judge(run: Path, judge: str) -> None:
    """score.yaml's first judge spelled as `judge`, which the archive's record would carry."""

    path = run / "score.yaml"
    text = path.read_text(encoding="utf-8")
    assert "example:judge-1" in text
    path.write_text(
        text.replace("example:judge-1", f"example:{judge}", 1), encoding="utf-8"
    )


def a_judge_with_a_path(run: Path) -> None:
    """score.yaml's first judge spelled as an absolute path."""

    with_judge(run, "/opt/models/example-judge")


def a_judge_with_a_home_path(run: Path) -> None:
    """score.yaml's first judge spelled as a home-relative path."""

    with_judge(run, "~/notes.txt")


def a_judge_with_a_loopback_url(run: Path) -> None:
    """score.yaml's first judge spelled as a URL at the expanded IPv6 loopback."""

    with_judge(run, "http://[0:0:0:0:0:0:0:1]/")


def a_score_of_another_tier(run: Path) -> None:
    """A public tier's score beside a plan over the private tier."""

    with_tier(run, "data/private")


def a_dangling_score_symlink(run: Path) -> None:
    """A symlink where score.yaml would be, pointing at nothing."""

    (run / "score.yaml").symlink_to(run / "nowhere.yaml")


def a_model_with_a_path(run: Path) -> None:
    """counts.json's model id spelled as a path, which run.yaml would carry."""

    path = run / "counts.json"
    counts = json.loads(path.read_text(encoding="utf-8"))
    counts["models"][0]["model"] = "/opt/models/stand-in-model"
    path.write_text(json.dumps(counts), encoding="utf-8")


def a_vote_with_a_credential(run: Path) -> None:
    """The first vote's model string carrying a bearer token."""

    path = run / IMAGE_VOTES
    lines = path.read_text(encoding="utf-8").splitlines()
    vote = json.loads(lines[0])
    vote["model"] = "judge-1-stand-in Bearer abcdefghijklmnopqrstuvwxyz0123"
    lines[0] = json.dumps(vote)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


@pytest.mark.parametrize(
    ("edit", "line"),
    [
        (missing, "plan.json: missing"),
        (not_json, "plan.json: json_invalid"),
        (outside_the_contract, "plan.json: seed: int_type"),
        (another_plan, "counts.json: plan: not the plan of plan.json"),
        (
            other_trajectories,
            "trajectories.json: trajectories: not the trajectories of plan.json",
        ),
        (score_a_folder, "score.yaml: a folder"),
        (a_tier_of_unknown_kind, "run.yaml: tier: kind unknown"),
        (generations_gone, "generations: missing"),
        (generations_empty, "generations: empty"),
        (a_stray_entry, "generations: entry 1: not a generation's file"),
        (
            a_stray_entry_with_a_newline,
            "generations: entry 1: not a generation's file",
        ),
        (
            a_generation_outside_the_contract,
            f"generations/{RULE_KEY}: calls: greater_than_equal",
        ),
        (a_generation_under_another_key, f"generations/{'3c' * 32}: names another key"),
        (votes_gone, "votes: missing"),
        (votes_without_a_file, "votes: holds no votes.jsonl"),
        (
            a_vote_outside_the_contract,
            "votes: file 1 of 2, line 2: modality: literal_error",
        ),
        (a_vote_that_is_no_json, "votes: file 2 of 2, line 3: json_invalid"),
        (
            a_reply_with_a_private_host,
            f"generations/{RULE_KEY}: reply: carries a private host",
        ),
        (a_reply_with_a_file_url, f"generations/{RULE_KEY}: reply: carries a file URL"),
        (
            a_reply_with_a_url_outside_the_url_form,
            f"generations/{RULE_KEY}: reply: carries a URL outside the URL form",
        ),
        (a_reply_with_a_path, f"generations/{RULE_KEY}: reply: carries a path"),
        (a_model_with_a_path, "run.yaml: models.0.model: carries a path"),
        (a_judge_with_a_path, "score.yaml: judges.0: carries a path"),
        (a_judge_with_a_home_path, "score.yaml: judges.0: carries a path"),
        (a_judge_with_a_loopback_url, "score.yaml: judges.0: carries a private host"),
        (
            a_vote_with_a_credential,
            "votes: file 1 of 2, line 1: model: carries a credential",
        ),
        (a_score_of_another_tier, "score.yaml: tier: differs from the run's"),
        (a_dangling_score_symlink, "score.yaml: a symlink"),
    ],
    ids=[
        "a-file-missing",
        "a-file-that-is-no-json",
        "a-record-outside-its-contract",
        "counts-of-another-plan",
        "trajectories-of-another-plan",
        "a-score-file-that-is-a-folder",
        "a-tier-of-unknown-kind",
        "no-generations-folder",
        "an-empty-generations-folder",
        "a-stray-entry-among-the-generations",
        "a-stray-entry-with-a-newline",
        "a-generation-outside-its-contract",
        "a-generation-under-another-key",
        "no-votes-folder",
        "no-votes-file",
        "a-vote-outside-its-contract",
        "a-cut-vote-line",
        "a-reply-with-a-private-host",
        "a-reply-with-a-file-url",
        "a-reply-with-a-url-outside-the-url-form",
        "a-reply-with-a-path",
        "a-model-with-a-path",
        "a-judge-with-a-path",
        "a-judge-with-a-home-path",
        "a-judge-with-a-loopback-url",
        "a-vote-with-a-credential",
        "a-score-of-another-tier",
        "a-dangling-score-symlink",
    ],
)
def test_the_work_folder_is_refused_by_file_and_kind_before_anything_is_written(
    tmp_path: Path, edit: Callable[[Path], None], line: str
) -> None:
    """A work folder the pack cannot take ends the command on one line, with nothing under --out.

    Such a folder: a file missing, unreadable as a record, disagreeing with plan.json, over a tier
    whose kind the folder's name does not say, or carrying a leak in a field or a cell. The line
    names the place, the field or column where there is one, and the kind, never a value or a path.
    """

    scored = edit in (
        a_judge_with_a_path,
        a_judge_with_a_home_path,
        a_judge_with_a_loopback_url,
        a_score_of_another_tier,
    )
    run = a_run(tmp_path, scored=scored)
    edit(run)
    out = tmp_path / "runs"

    assert refused(["pack", "run", "--run", str(run), "--out", str(out)]) == (
        REFUSED + line
    )
    assert not out.exists()


# The readers' crafts of rounds twenty-two to twenty-six, each planted in the three records the pack writes: the rule generation's reply, counts.json's model id and the first vote's model, with the
# kind the browser's reading gives under the URL form: round twenty-three's the forms inside a public URL's path, the file root and the one-letter scheme; round twenty-four's the loopback before a
# closer or a comma and a public host; round twenty-five's the loopback before Markdown emphasis and a public host and two CJK letters as a host; round twenty-six's the house step's, a loopback
# before underscores and a public host, a trailing hyphen, a zero-width space before a word, a closer and an at sign, which the browser reads no URL from, an ideographic period in an opaque
# host, and a scheme after a list's hyphen, bare and in a public URL's path.
CRAFTS = [
    (
        "a-thirty-eight-character-password",
        "https://example.com:" + "z" * 38 + "@example.org/",
        "a credential",
    ),
    (
        "a-thirty-nine-character-password",
        "https://example.com:" + "z" * 39 + "@example.org/",
        "a credential",
    ),
    ("a-bracketed-password", "https://example.com:pw[1]@localhost/", "a credential"),
    (
        "a-host-with-two-leading-underscores",
        "http://__service.local/",
        "a private host",
    ),
    ("a-host-with-a-leading-hyphen", "http://-dev.local/", "a private host"),
    (
        "a-port-above-the-range",
        "https://example.com:65536/",
        "a URL outside the URL form",
    ),
    (
        "a-query-token-split-by-a-continuation-and-a-line-feed",
        "https://example.com/?token=abcd\\\nefgh\nijklmnop",
        "a credential",
    ),
    (
        "a-loopback-url-in-a-public-urls-path",
        "https://example.com/http://localhost:8000/a",
        "a private host",
    ),
    (
        "a-user-information-url-in-a-public-urls-path",
        "https://example.com/https://user:pw@example.org/",
        "a credential",
    ),
    (
        "a-file-url-in-a-public-urls-path",
        "https://example.com/file:///etc/hosts",
        "a file URL",
    ),
    (
        "a-percent-encoded-loopback-url-in-a-public-urls-path",
        "https://example.com/http%3A%2F%2Flocalhost",
        "a private host",
    ),
    ("the-file-root-with-one-slash", "file:/", "a file URL"),
    ("the-file-root-with-three-slashes", "file:///", "a file URL"),
    ("a-loopback-name-under-a-one-letter-scheme", "x://localhost", "a private host"),
    (
        "user-information-under-a-one-letter-scheme",
        "x://user:pw@example.org/",
        "a credential",
    ),
    (
        "a-loopback-link-target-before-a-closer-and-a-public-host",
        "[link](https://example.com/http://localhost)example.org",
        "a private host",
    ),
    (
        "a-loopback-in-a-public-urls-path-before-a-comma-and-a-public-host",
        "https://example.com/http://localhost,example.org",
        "a private host",
    ),
    (
        "emphasis-and-a-public-host-after-a-loopback-name",
        "**http://localhost**example.org",
        "a private host",
    ),
    ("two-cjk-letters-as-a-host", "http://\u4f8b\u5b50", "a private host"),
    (
        "underscores-and-a-public-host-after-a-loopback-name",
        "__http://localhost__.example.org",
        "a private host",
    ),
    ("a-trailing-hyphen-after-a-public-host", "http://example.com-", "a private host"),
    (
        "a-zero-width-space-and-a-word-after-a-public-url",
        "https://example.com\u200bhere",
        "a private host",
    ),
    (
        "a-closer-and-an-at-sign-after-a-loopback-name",
        "http://localhost)@",
        "a URL outside the URL form",
    ),
    (
        "an-ideographic-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\u3002local/",
        "a private host",
    ),
    ("a-loopback-after-a-list-hyphen", "-http://localhost:8000", "a private host"),
    (
        "a-loopback-after-a-hyphen-in-a-public-urls-path",
        "https://example.com/-http://localhost",
        "a private host",
    ),
]


def with_model(run: Path, text: str) -> None:
    """counts.json's first model id set to `text`, which run.yaml would carry."""

    path = run / "counts.json"
    counts = json.loads(path.read_text(encoding="utf-8"))
    counts["models"][0]["model"] = text
    path.write_text(json.dumps(counts), encoding="utf-8")


def with_vote_model(run: Path, text: str) -> None:
    """The first vote's model string set to `text`, which votes.parquet would carry."""

    path = run / IMAGE_VOTES
    lines = path.read_text(encoding="utf-8").splitlines()
    vote = json.loads(lines[0])
    vote["model"] = text
    lines[0] = json.dumps(vote)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


PLACES = [
    ("reply", with_reply, f"generations/{RULE_KEY}: reply"),
    ("model", with_model, "run.yaml: models.0.model"),
    ("vote", with_vote_model, "votes: file 1 of 2, line 1: model"),
]


@pytest.mark.parametrize(
    ("plant", "place"),
    [(plant, place) for _, plant, place in PLACES],
    ids=[name for name, _, _ in PLACES],
)
@pytest.mark.parametrize(
    ("text", "kind"),
    [(text, kind) for _, text, kind in CRAFTS],
    ids=[name for name, _, _ in CRAFTS],
)
def test_every_craft_is_refused_in_each_of_the_three_files(
    tmp_path: Path, plant: Callable[[Path, str], None], place: str, text: str, kind: str
) -> None:
    """A reader's craft planted in a reply, a model id or a vote ends the pack on the field's line with its kind, and nothing is written under --out: what leak_kind refuses, the pack refuses in every file it writes."""

    run = a_run(tmp_path, scored=False)
    plant(run, text)
    out = tmp_path / "runs"

    # A model id admits no line break: the contract refuses the field by its shape before the leak pass reads it, a refusal still.
    line = f"{place}: carries {kind}"
    if place == "run.yaml: models.0.model" and "\n" in text:
        line = "counts.json: models: string_pattern_mismatch"

    assert (
        refused(["pack", "run", "--run", str(run), "--out", str(out)]) == REFUSED + line
    )
    assert not out.exists()


def archive_made(out: Path) -> Path:
    """The example run's archive folder under the runs root, made with the tier's folder on the way."""

    (out / UNDER).mkdir(parents=True)

    return out / UNDER


def a_file_named(name: str) -> Callable[[Path], None]:
    """A planter of a file in the archive's folder by name."""

    def plant(out: Path) -> None:
        (archive_made(out) / name).write_text("left here\n", encoding="utf-8")

    return plant


def a_folder_named_run_yaml(out: Path) -> None:
    """A folder where run.yaml would be."""

    (archive_made(out) / "run.yaml").mkdir()


def a_link_named_votes_parquet(out: Path) -> None:
    """A symlink where votes.parquet would be, pointing at a file beside --out."""

    target = out.parent / "elsewhere.parquet"
    target.write_bytes(b"")
    (archive_made(out) / "votes.parquet").symlink_to(target)


def a_tier_folder_that_is_a_symlink(out: Path) -> None:
    """A symlink where the tier's folder would be, pointing at a folder beside --out, through which the archive would land outside it."""

    aside = out.parent / "aside"
    aside.mkdir()
    (out / UNDER.parent).symlink_to(aside)


def a_run_folder_that_is_a_file(out: Path) -> None:
    """A file where the run's folder would be."""

    (out / UNDER.parent).mkdir()
    (out / UNDER).write_text("left here\n", encoding="utf-8")


def entries_of(folder: Path) -> list[tuple[str, str]]:
    """Every entry under the folder by its path from it and kind, a symlink before anything else and never followed, so a test sees the tree left as it was."""

    kinds = []
    for entry in sorted(folder.rglob("*")):
        kind = "link" if entry.is_symlink() else "folder" if entry.is_dir() else "file"
        kinds.append((str(entry.relative_to(folder)), kind))

    return kinds


@pytest.mark.parametrize(
    ("scored", "plant", "line"),
    [
        (
            True,
            a_file_named("notes.txt"),
            "--out: public/example: entry 1: not one of the archive's files",
        ),
        (
            False,
            a_file_named("score.yaml"),
            "--out: public/example: score.yaml: present, and the run is unscored",
        ),
        (True, a_folder_named_run_yaml, "--out: public/example: entry 1: a folder"),
        (
            True,
            a_link_named_votes_parquet,
            "--out: public/example: entry 1: a symlink",
        ),
        (True, a_tier_folder_that_is_a_symlink, "--out: public: a symlink"),
        (True, a_run_folder_that_is_a_file, "--out: public/example: not a folder"),
    ],
    ids=[
        "a-foreign-file",
        "a-score-file-of-an-unscored-run",
        "a-folder-named-run-yaml",
        "a-symlink-named-votes-parquet",
        "a-tier-folder-that-is-a-symlink",
        "a-run-folder-that-is-a-file",
    ],
)
def test_an_out_holding_what_the_archive_cannot_take_is_refused_by_its_entry(
    tmp_path: Path, scored: bool, plant: Callable[[Path], None], line: str
) -> None:
    """The archive is its files and nothing else, and the pack deletes nothing and writes through no link: an --out holding what the archive cannot take is refused before anything is written.

    What it cannot take: a foreign entry in the archive's folder, a score.yaml there while the run
    is unscored, an entry under an archive name that is no regular file, a folder or a symlink, or
    a tier or run folder on the way that is a symlink or no folder. The refusal names the folder
    under --out, the entry by its position or its fixed name, and the kind, and the tree is left as
    it was.
    """

    run = a_run(tmp_path, scored)
    out = tmp_path / "runs"
    out.mkdir(parents=True)
    plant(out)
    before = entries_of(out)

    assert refused(["pack", "run", "--run", str(run), "--out", str(out)]) == (
        REFUSED + line
    )
    assert entries_of(out) == before


def test_the_flags_are_required_and_a_run_that_is_no_folder_is_refused_without_its_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line without --out, or with a --run that is no folder, is argparse's refusal, exit 2, naming the flag and never the value typed."""

    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "run", "--run", str(tmp_path)])
    assert stopped.value.code == 2
    assert "--out" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stopped:
        ran(
            [
                "pack",
                "run",
                "--run",
                str(tmp_path / "nowhere"),
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert stopped.value.code == 2
    printed = capsys.readouterr().err
    assert "argument --run: not a folder" in printed
    assert "nowhere" not in printed

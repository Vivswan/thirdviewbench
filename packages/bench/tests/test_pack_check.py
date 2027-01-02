"""The pack's check action over the example run's archive: green on what pack run wrote at <tier>/<run_id> under the runs root, red by file, place and kind on an edited, missing or foreign file.

The edits are made to the archive after a pack, one per case, so each line pins one way the check
names a difference.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.contracts import place_among
from helpers.denial import no_descriptor_left
from pydantic import BaseModel

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.pack import (
    ARCHIVE,
    GENERATIONS_TABLE,
    ArchiveFile,
    RunFile,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.votes import Vote
from thirdviewbench.pack.check import checked, table_problems
from thirdviewbench.pack.run import packed as pack_written
from thirdviewbench.pack.work import read_work
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "pack"
RUN = DATA / "run"

# The score file the scored variant adds beside the run's records: the score command's own pinned example.
SCORE = PACKAGE / "tests" / "data" / "score" / "score.yaml"

# What the check prints when the archive agrees with the work folder.
OK = "pack check: the archive holds what the work folder holds\n"

# Where the example run's archive sits under --out: its tier's folder and the run's, the work folder's name.
UNDER = Path("public") / "example"


def ran(argv: list[str]) -> None:
    """The command as its line runs it, in this process."""

    args = build_parser().parse_args(argv)
    args.run(args)


def packed(tmp_path: Path, scored: bool) -> tuple[Path, Path]:
    """The example run copied under tmp_path, scored when asked, and packed for the public repository: the work folder and the runs root, the archive at UNDER below it."""

    run = tmp_path / "work" / "runs" / "example"
    shutil.copytree(RUN, run)
    if scored:
        shutil.copy(SCORE, run / "score.yaml")
    out = tmp_path / "runs"
    ran(["pack", "run", "--run", str(run), "--out", str(out)])

    return run, out


def given(folder: Path) -> GivenFolder:
    """A folder as a flag would carry it: typed as its path, resolved to the same."""

    return GivenFolder(Given(str(folder)), folder)


@pytest.mark.parametrize("scored", [False, True], ids=["unscored", "scored"])
def test_the_archive_pack_run_wrote_checks_green(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], scored: bool
) -> None:
    """The check reads back what the pack wrote: run.yaml, the two tables and score.yaml when scored agree with the work folder, field by field, and the one line says so."""

    run, out = packed(tmp_path, scored)
    capsys.readouterr()

    ran(["pack", "check", "--run", str(run), "--out", str(out)])

    assert capsys.readouterr() == (OK, "")


def another_seed(out: Path) -> None:
    """run.yaml with the plan's seed changed."""

    path = out / "run.yaml"
    path.write_text(
        path.read_text(encoding="utf-8").replace("seed: 7", "seed: 8", 1),
        encoding="utf-8",
    )


def run_file_gone(out: Path) -> None:
    """No run.yaml."""

    (out / "run.yaml").unlink()


def a_stray_key(out: Path) -> None:
    """run.yaml with a key the contract does not declare."""

    path = out / "run.yaml"
    path.write_text(
        path.read_text(encoding="utf-8") + "notes: left here\n", encoding="utf-8"
    )


def score_edited(out: Path) -> None:
    """score.yaml with a comment appended: the same record, other bytes than the writer emits."""

    (out / "score.yaml").write_bytes((out / "score.yaml").read_bytes() + b"# more\n")


def score_gone(out: Path) -> None:
    """No score.yaml."""

    (out / "score.yaml").unlink()


def score_added(out: Path) -> None:
    """A score.yaml beside an unscored run's archive."""

    shutil.copy(SCORE, out / "score.yaml")


def rewritten(path: Path, table: pa.Table) -> None:
    """The table written back where it was under pyarrow's default settings: other bytes than the writer emits, so the check names the file first, then reads the rows for the finding behind it."""

    pq.write_table(table, path)


def cell_rewritten(out: Path, name: str, column: str, row: int, text: str) -> None:
    """The table under `name` with one string cell replaced, `row` counted from 0, and written back through rewritten()."""

    path = out / name
    table = pq.read_table(path)
    cells = table.column(column).to_pylist()
    cells[row] = text
    index = table.schema.get_field_index(column)
    rewritten(
        path,
        table.set_column(
            index, table.schema.field(index), pa.array(cells, pa.string())
        ),
    )


def a_reply_changed(out: Path) -> None:
    """generations.parquet with the first row's reply changed."""

    cell_rewritten(out, "generations.parquet", "reply", 0, "test_b.py\ntest_a.py")


def a_vote_dropped(out: Path) -> None:
    """votes.parquet with its last row gone."""

    path = out / "votes.parquet"
    table = pq.read_table(path)
    rewritten(path, table.slice(0, table.num_rows - 1))


def a_vote_cell_broken(out: Path) -> None:
    """votes.parquet with the second row's answer no longer JSON."""

    cell_rewritten(out, "votes.parquet", "answer", 1, "{not json")


def a_vote_outside_the_contract(out: Path) -> None:
    """votes.parquet with the third row's modality a word the contract does not know."""

    cell_rewritten(out, "votes.parquet", "modality", 2, "audio")


def a_recompressed_table(out: Path) -> None:
    """generations.parquet written again under another compression: the same rows, other bytes."""

    path = out / "generations.parquet"
    pq.write_table(pq.read_table(path), path, compression="snappy")


def a_duplicate_key_in_a_code_cell(out: Path) -> None:
    """generations.parquet with the first row's code cell holding its kind twice: the same record on read-back, other bytes."""

    code = pq.read_table(out / "generations.parquet").column("code")[0].as_py()
    cell_rewritten(out, "generations.parquet", "code", 0, code[:-1] + ',"kind":"tree"}')


def a_json_cell_nested_past_the_bound(out: Path) -> None:
    """generations.parquet with the first row's positions cell nested 1,025 deep: json's own parser reads it and the contract refuses the value; the bounded loader refuses the cell by its kind first."""

    deep = "[" * 1025 + "1" + "]" * 1025
    cell_rewritten(out, "generations.parquet", "positions", 0, deep)


def a_json_cell_past_the_digits(out: Path) -> None:
    """votes.parquet with the second row's answer holding a 4,301-digit integer: json's own parser raises the interpreter's ValueError, said as json_invalid; the bounded loader says the kind."""

    cell_rewritten(out, "votes.parquet", "answer", 1, "[" + "1" * 4301 + "]")


def a_column_dropped(out: Path) -> None:
    """generations.parquet without its calls column."""

    path = out / "generations.parquet"
    table = pq.read_table(path)
    rewritten(path, table.drop_columns(["calls"]))


def a_table_gone(out: Path) -> None:
    """No votes.parquet."""

    (out / "votes.parquet").unlink()


def a_table_of_garbage(out: Path) -> None:
    """generations.parquet holding bytes no reader takes."""

    (out / "generations.parquet").write_bytes(b"PAR1 not a parquet file")


def a_foreign_file(out: Path) -> None:
    """A file that is none of the archive's, sorting second."""

    (out / "notes.txt").write_text("left here\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("scored", "edit", "lines"),
    [
        (True, another_seed, ["run.yaml: plan.seed: differs"]),
        (True, run_file_gone, ["run.yaml: missing"]),
        (
            True,
            a_stray_key,
            [
                f"run.yaml: {place_among(RunFile.model_fields, 'notes')}: Extra inputs are not permitted"
            ],
        ),
        (True, score_edited, ["score.yaml: not as the writer emits it"]),
        (True, score_gone, ["score.yaml: missing"]),
        (False, score_added, ["score.yaml: present, and the run is unscored"]),
        (
            True,
            a_reply_changed,
            [
                "generations.parquet: not as the writer emits it",
                "generations.parquet: row 1: reply: differs",
            ],
        ),
        (
            True,
            a_vote_dropped,
            [
                "votes.parquet: not as the writer emits it",
                "votes.parquet: 3 row(s), the work folder holds 4",
            ],
        ),
        (
            True,
            a_vote_cell_broken,
            [
                "votes.parquet: not as the writer emits it",
                "votes.parquet: row 2: json_invalid",
            ],
        ),
        (
            True,
            a_vote_outside_the_contract,
            [
                "votes.parquet: not as the writer emits it",
                "votes.parquet: row 3: modality: literal_error",
            ],
        ),
        (
            True,
            a_recompressed_table,
            ["generations.parquet: not as the writer emits it"],
        ),
        (
            True,
            a_duplicate_key_in_a_code_cell,
            ["generations.parquet: not as the writer emits it"],
        ),
        (
            True,
            a_json_cell_nested_past_the_bound,
            [
                "generations.parquet: not as the writer emits it",
                "generations.parquet: row 1: JSON nested past 1024 levels",
            ],
        ),
        (
            True,
            a_json_cell_past_the_digits,
            [
                "votes.parquet: not as the writer emits it",
                "votes.parquet: row 2: an integer past 4300 digits",
            ],
        ),
        (
            True,
            a_column_dropped,
            [
                "generations.parquet: not as the writer emits it",
                "generations.parquet: schema: differs",
            ],
        ),
        (True, a_table_gone, ["votes.parquet: missing"]),
        (
            True,
            a_table_of_garbage,
            [
                "generations.parquet: not as the writer emits it",
                "generations.parquet: unreadable as a Parquet file",
            ],
        ),
        (
            True,
            a_foreign_file,
            ["--out: public/example: entry 2: not one of the archive's files"],
        ),
    ],
    ids=[
        "a-field-of-run-yaml",
        "run-yaml-missing",
        "run-yaml-outside-its-contract",
        "score-edited",
        "score-missing",
        "score-present-while-unscored",
        "a-cell-of-the-generations",
        "a-vote-row-dropped",
        "a-json-cell-broken",
        "a-vote-outside-its-contract",
        "a-recompressed-table",
        "a-duplicate-key-in-a-code-cell",
        "a-json-cell-nested-past-the-bound",
        "a-json-cell-past-the-digits",
        "a-column-dropped",
        "a-table-missing",
        "a-table-of-garbage",
        "a-foreign-file",
    ],
)
def test_an_edited_archive_checks_red_by_file_place_and_kind(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    scored: bool,
    edit: Callable[[Path], None],
    lines: list[str],
) -> None:
    """One edit to the archive after a pack is red on stderr by the file and the kind, never a value, with the count last and exit 1, and nothing on stdout.

    A table's other bytes than the writer emits come first, then the row and field for the reader's
    benefit.
    """

    run, out = packed(tmp_path, scored)
    edit(out / UNDER)
    capsys.readouterr()

    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "check", "--run", str(run), "--out", str(out)])

    assert stopped.value.code == 1
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err.splitlines() == [*lines, f"{len(lines)} problem(s) under --out"]


def test_every_problem_is_said_in_one_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check does not stop at the first problem: a missing table and an edited run.yaml are two lines of one run, in the archive's order, counted together."""

    run, out = packed(tmp_path, scored=True)
    another_seed(out / UNDER)
    a_table_gone(out / UNDER)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        ran(["pack", "check", "--run", str(run), "--out", str(out)])

    assert capsys.readouterr().err.splitlines() == [
        "run.yaml: plan.seed: differs",
        "votes.parquet: missing",
        "2 problem(s) under --out",
    ]


def test_a_folder_named_score_yaml_is_a_problem_line_beside_the_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder where score.yaml should be once ended the check on an OS error before the other files were read: it is one problem line by place and kind, and the run.yaml difference still stands beside it."""

    run, out = packed(tmp_path, scored=True)
    another_seed(out / UNDER)
    (out / UNDER / "score.yaml").unlink()
    (out / UNDER / "score.yaml").mkdir()
    capsys.readouterr()

    with pytest.raises(SystemExit):
        ran(["pack", "check", "--run", str(run), "--out", str(out)])

    assert capsys.readouterr().err.splitlines() == [
        "run.yaml: plan.seed: differs",
        "score.yaml: a folder",
        "2 problem(s) under --out",
    ]


def test_a_table_that_cannot_be_read_ends_the_check_by_its_name_and_the_errno(
    tmp_path: Path,
) -> None:
    """A table the system will not open once printed as malformed: an OS error with an errno keeps the errno's words at the file's name, and the malformed kind is for a file the reader takes and cannot parse.

    The denial is the process's descriptor limit at zero around the read, which the system refuses
    for root too; the work folder is read before it.
    """

    run, out = packed(tmp_path, scored=True)
    work = read_work(run)
    table = next(file for file in ARCHIVE if file.name == GENERATIONS_TABLE)
    records: list[BaseModel] = [*work.generations]

    with no_descriptor_left(), pytest.raises(OSError) as denied:
        table_problems(out / UNDER, table, records)

    assert str(denied.value) == "generations.parquet: Too many open files"


def test_every_entry_under_out_is_held_to_the_writers_regular_file_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A symlink to identical bytes under each archive name once passed the check: the check accepts nothing the writer would refuse, so a symlink or a folder under an archive name is a problem line by name and kind, in the declaration's order."""

    run, out = packed(tmp_path, scored=True)
    aside = tmp_path / "aside"
    aside.mkdir()
    for name in ("run.yaml", "score.yaml", "generations.parquet", "votes.parquet"):
        (out / UNDER / name).rename(aside / name)
        (out / UNDER / name).symlink_to(aside / name)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        ran(["pack", "check", "--run", str(run), "--out", str(out)])

    assert capsys.readouterr().err.splitlines() == [
        "run.yaml: a symlink",
        "score.yaml: a symlink",
        "generations.parquet: a symlink",
        "votes.parquet: a symlink",
        "4 problem(s) under --out",
    ]


def test_a_dangling_symlink_named_score_yaml_is_a_problem_on_an_unscored_archive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unscored archive with a dangling score.yaml symlink once passed the check, since nothing existed at the name: the symlink is read first and named as one."""

    run, out = packed(tmp_path, scored=False)
    (out / UNDER / "score.yaml").symlink_to(tmp_path / "nowhere.yaml")
    capsys.readouterr()

    with pytest.raises(SystemExit):
        ran(["pack", "check", "--run", str(run), "--out", str(out)])

    assert capsys.readouterr().err.splitlines() == [
        "score.yaml: a symlink",
        "1 problem(s) under --out",
    ]


def test_a_file_declared_in_the_archive_is_written_read_back_and_reported_by_construction(
    tmp_path: Path,
) -> None:
    """A fifth name added to the hand lists once left a missing and a malformed fifth file green: the writer and the check iterate the contract's one declaration.

    So a declared table is written, read back, and reported missing or unreadable, and undeclared
    it is a foreign entry.
    """

    run, out = packed(tmp_path, scored=True)
    extra = ArchiveFile(name="judgments.parquet", kind="table", model=Vote)
    files = (*ARCHIVE, extra)

    written = packed_files(run, out, files)

    assert [Path(name).name for name in written] == [
        "run.yaml",
        "score.yaml",
        "generations.parquet",
        "votes.parquet",
        "judgments.parquet",
    ]
    assert checked(given(run), out, files=files) == []

    (out / UNDER / "judgments.parquet").unlink()
    assert checked(given(run), out, files=files) == ["judgments.parquet: missing"]

    (out / UNDER / "judgments.parquet").write_bytes(b"PAR1 not a parquet file")
    assert checked(given(run), out, files=files) == [
        "judgments.parquet: not as the writer emits it",
        "judgments.parquet: unreadable as a Parquet file",
    ]
    assert checked(given(run), out) == [
        "--out: public/example: entry 2: not one of the archive's files"
    ]


def packed_files(run: Path, out: Path, files: tuple[ArchiveFile, ...]) -> list[str]:
    """The archive written over `files` through the library, as the command would with the contract's own."""

    return pack_written(given(run), given(out), files=files)


def test_the_archive_is_read_where_run_yamls_tier_kind_puts_it_never_where_a_path_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A personal-tier archive checks green at personal/example under --out, and moved under the public tier's folder it is missing to the check: the folder read is the tier kind's, so a run misfiled by hand never passes as another tier's."""

    run, out = packed(tmp_path, scored=False)
    shutil.rmtree(out)
    for name in ("plan.json", "counts.json"):
        path = run / name
        document = json.loads(path.read_text(encoding="utf-8"))
        plan = document if name == "plan.json" else document["plan"]
        plan["tier"] = "data/personal"
        path.write_text(json.dumps(document), encoding="utf-8")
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
    capsys.readouterr()

    ran(["pack", "check", "--run", str(run), "--out", str(out)])
    assert capsys.readouterr() == (OK, "")

    (out / "personal").rename(out / "public")
    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "check", "--run", str(run), "--out", str(out)])
    assert str(stopped.value) == "pack check: --out: personal/example: missing"


def test_a_work_folder_that_refuses_or_an_out_that_is_no_folder_ends_the_check_by_place(
    tmp_path: Path,
) -> None:
    """The check reads the work folder as the pack does, so its refusals are the pack's; an --out that is not there, an archive folder not there under it, or a tier folder that is a symlink is said by the flag and the place."""

    run, out = packed(tmp_path, scored=True)

    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "check", "--run", str(run), "--out", str(tmp_path / "nowhere")])
    assert str(stopped.value) == "pack check: --out: missing"

    (out / UNDER).rename(out / "public" / "other")
    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "check", "--run", str(run), "--out", str(out)])
    assert str(stopped.value) == "pack check: --out: public/example: missing"

    (out / "public").rename(tmp_path / "aside")
    (out / "public").symlink_to(tmp_path / "aside")
    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "check", "--run", str(run), "--out", str(out)])
    assert str(stopped.value) == "pack check: --out: public: a symlink"

    (run / "counts.json").unlink()
    with pytest.raises(SystemExit) as stopped:
        ran(["pack", "check", "--run", str(run), "--out", str(out)])
    assert str(stopped.value) == "pack check: counts.json: missing"

"""The refusals of the adapters and the survey over a row, a file or a saved output that plants a sentence where a value belongs: each names the place and the kind, never the sentence, a parser's excerpt of it or pydantic's input_value.

What would drift silently: a refusal is one line on the command's stderr, and the survey reads
session logs, so a value, a parser's message or pydantic's input_value in it puts a session's
words there. Every site below once did, and each is pinned to its whole line.
"""

import errno
import json
import os
import re
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import numpy
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.survey import ISSUES, PINNED

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Message, Run
from thirdviewbench.data.survey.refilter import refilter
from thirdviewbench.data.survey.run import Options, planned, survey
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import folder, jsonl, parquet
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    declared,
    placed,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker.worker import scrubbed_run
from thirdviewbench.testing import ROW_GROUP_SIZE, options_of, reading, rows_of

# A sentence a row, a file or a saved output plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the row planted"

# A number a row plants where a verdict belongs: a refusal names the field and the values it takes, never this one.
PLANTED_NUMBER = 424242

# A path a source builds a source id from, as a folder reader would from a listing: the scrub's refusal never carries it.
PLANTED_PATH = "example-listed-job/example-listed-run"

# A trajectory column whose second event is of a type the format does not define, the planted sentence.
PLANTED_EVENTS = json.dumps(
    {
        "events": [
            {"type": "prompt", "messages": [{"role": "user", "content": "fix it"}]},
            {"type": PLANTED},
        ]
    }
)


def refused(read: Callable[[], object], message: str) -> None:
    """read() raises a ValueError whose whole text is `message`, carrying neither the planted sentence nor the planted number."""

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as error:
        read()

    said = str(error.value)
    assert PLANTED not in said
    assert str(PLANTED_NUMBER) not in said


@pytest.fixture(scope="module")
def surveyed(tmp_path_factory: pytest.TempPathFactory) -> Options:
    """One survey of the leaderboard's hand-written folder, its outputs under a folder of this module's own, which each case copies before planting."""

    options = options_of(
        PINNED, "deepswe-leaderboard", tmp_path_factory.mktemp("surveyed")
    )
    survey(options)

    return options


def planted_copy(
    options: Options, folder: Path, name: str, rewrite: Callable[[str], str]
) -> Options:
    """The options over a copy of the surveyed outputs under `folder`, the file `name` rewritten."""

    shutil.copytree(options.out, folder)
    path = folder / name
    path.write_text(rewrite(path.read_text(encoding="utf-8")), encoding="utf-8")

    return replace(options, out=folder)


def planted_in(field: str, line: int | None = None) -> Callable[[str], str]:
    """The rewrite that puts the planted sentence under `field`: of the JSON on `line`, counted from one, or of the whole document."""

    def rewrite(text: str) -> str:
        if line is None:
            document = json.loads(text)
            document[field] = PLANTED
            return json.dumps(document, indent=2)

        lines = text.split("\n")
        record = json.loads(lines[line - 1])
        record[field] = PLANTED
        lines[line - 1] = json.dumps(record)
        return "\n".join(lines)

    return rewrite


def planted_ref() -> Callable[[str], str]:
    """The rewrite that puts the planted sentence in place of the recorded tier table's hash."""

    def rewrite(text: str) -> str:
        document = json.loads(text)
        document["tiers"]["ref"] = PLANTED
        return json.dumps(document, indent=2)

    return rewrite


def planted_kind() -> Callable[[str], str]:
    """The rewrite that puts the planted sentence in place of the recorded revision's kind."""

    def rewrite(text: str) -> str:
        document = json.loads(text)
        document["revision"]["kind"] = PLANTED
        return json.dumps(document, indent=2)

    return rewrite


def planted_line(line: int) -> Callable[[str], str]:
    """The rewrite that puts the planted sentence in place of the JSON on `line`, counted from one."""

    def rewrite(text: str) -> str:
        lines = text.split("\n")
        lines[line - 1] = PLANTED
        return "\n".join(lines)

    return rewrite


@pytest.mark.parametrize(
    ("name", "rewrite", "line"),
    [
        (
            "summaries.jsonl",
            planted_in("pillar", line=1),
            "summaries.jsonl:1: pillar: literal_error",
        ),
        ("summaries.jsonl", planted_line(2), "summaries.jsonl:2: json_invalid"),
        (
            "hand-check.jsonl",
            planted_in("human_turns", line=1),
            "hand-check.jsonl:1: human_turns: list_type",
        ),
        ("funnel.json", planted_in("runs_in"), "funnel.json: runs_in: int_parsing"),
        ("funnel.json", planted_in(PLANTED), "funnel.json: extra_forbidden"),
        ("funnel.json", planted_ref(), "funnel.json: tiers: string_pattern_mismatch"),
        ("funnel.json", planted_kind(), "funnel.json: revision: union_tag_invalid"),
        (
            "funnel.json",
            planted_in("source"),
            "funnel.json: source: is not the source given",
        ),
        (
            "hand-check.jsonl",
            planted_in("raw_session_sha256", line=1),
            "hand-check.jsonl:1: raw_session_sha256: string_pattern_mismatch",
        ),
    ],
    ids=[
        "a planted pillar",
        "a line that is no JSON",
        "planted human turns",
        "planted runs in",
        "a planted key",
        "a planted table hash",
        "a planted revision kind",
        "a planted source",
        "a planted run id",
    ],
)
def test_a_saved_output_outside_its_contract_is_refused_by_file_line_place_and_kind(
    surveyed: Options,
    tmp_path: Path,
    name: str,
    rewrite: Callable[[str], str],
    line: str,
) -> None:
    """A refilter reads the survey's own outputs again: a sentence planted in one, as a field's value or a whole line, is refused by the file's name, the line, the field and the kind, never by the sentence or the folder.

    pydantic's own message would print the sentence as input_value; the source and run id checks
    would print it as the stored name, so each prints a stored value only in its registered or
    well-formed shape.
    """

    options = planted_copy(surveyed, tmp_path / "out", name, rewrite)

    assert options.out.is_absolute() and str(options.out) not in line
    refused(lambda: refilter(options), line)


@pytest.mark.parametrize(
    ("name", "state", "line"),
    [
        ("summaries.jsonl", "missing", "summaries.jsonl: missing"),
        ("summaries.jsonl", "a folder", "summaries.jsonl: a folder"),
        ("funnel.json", "missing", "funnel.json: missing"),
        ("funnel.json", "denied", "funnel.json: Permission denied"),
    ],
    ids=[
        "no summaries",
        "a folder named summaries",
        "no funnel",
        "a denied funnel",
    ],
)
def test_a_saved_output_the_system_will_not_read_is_refused_by_name_and_kind_never_by_path(
    surveyed: Options,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    state: str,
    line: str,
) -> None:
    """A refilter over an absolute --out whose summaries.jsonl or funnel.json is gone, a folder, or one the system refuses to open is refused by the file's name and the kind, the system's own message and its path on no line."""

    options = planted_copy(surveyed, tmp_path / "out", name, lambda text: text)
    path = options.out / name
    path.unlink()
    if state == "a folder":
        path.mkdir()
    if state == "denied":
        path.write_text("{}", encoding="utf-8")
        read_text = Path.read_text

        def refused_read(self: Path, *arguments: object, **options: object) -> str:
            if self == path:
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            return read_text(self, *arguments, **options)

        monkeypatch.setattr(Path, "read_text", refused_read)

    with pytest.raises(ValueError) as error:
        refilter(options)

    assert str(error.value) == line
    assert str(options.out) not in str(error.value)


@pytest.mark.parametrize(
    ("name", "numbered"),
    [("funnel.json", False), ("summaries.jsonl", True), ("hand-check.jsonl", True)],
    ids=["funnel", "summaries", "hand-check"],
)
def test_a_saved_output_that_is_no_utf_8_is_refused_by_name_line_and_kind_never_by_the_codecs_words(
    surveyed: Options, tmp_path: Path, name: str, numbered: bool
) -> None:
    """A byte no UTF-8 decoder takes, planted on the LAST line of a saved output, is refused by the file's name, the line where the reader reads lines, and the one kind, never by the codec's own message with its byte and position.

    The last line, never the first: the codec fails on the line that holds the byte, past the open,
    so a boundary around the open alone would let its message through.
    """

    options = planted_copy(surveyed, tmp_path / "out", name, lambda text: text)
    path = options.out / name
    lines = path.read_bytes().rstrip(b"\n").split(b"\n")
    last = len(lines)
    assert last > 1
    lines[-1] = lines[-1][:1] + b"\xff" + lines[-1][1:]
    path.write_bytes(b"\n".join(lines) + b"\n")
    expected = f"{name}: not UTF-8"
    if numbered:
        expected = f"{name}:{last}: not UTF-8"

    with pytest.raises(ValueError) as error:
        refilter(options)

    assert str(error.value) == expected
    assert "codec" not in str(error.value)


def refusing_stat(target: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every stat of `target` raises what a revoked directory permission raises, every other stat answers as before: an injected failure, since CI runs as root and no chmod would refuse it."""

    stat = os.stat

    def refused(path: object, *arguments: object, **keywords: object) -> os.stat_result:
        if os.fspath(path) == str(target):
            raise PermissionError(errno.EACCES, "Permission denied", str(target))
        return stat(path, *arguments, **keywords)

    monkeypatch.setattr(os, "stat", refused)


def test_a_hand_check_whose_stat_the_system_refuses_ends_the_command_by_name_and_kind_never_by_path(
    surveyed: Options, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refilter asks whether hand-check.jsonl is there before reading it: a stat the system refuses ends the command, exit 1, on the one line survey: hand-check.jsonl: Permission denied, the folder on no line and the sample never silently dropped."""

    options = planted_copy(
        surveyed, tmp_path / "out", "hand-check.jsonl", lambda text: text
    )
    args = build_parser().parse_args(
        [
            "survey",
            "deepswe-leaderboard",
            "--out",
            str(options.out),
            "--refilter",
            "--tokenizer",
            "words",
        ]
    )
    refusing_stat(options.out / "hand-check.jsonl", monkeypatch)

    with pytest.raises(SystemExit) as ended:
        args.run(args)

    assert ended.value.code == "survey: hand-check.jsonl: Permission denied"
    assert str(options.out) not in str(ended.value)


def test_the_command_prints_a_saved_output_s_refusal_by_place_and_kind(
    surveyed: Options, tmp_path: Path
) -> None:
    """The command's one survey: line for a planted hand-check.jsonl names the file, the line, the field and the kind as the reader words them and ends the command, with the sentence nowhere in it."""

    options = planted_copy(
        surveyed,
        tmp_path / "out",
        "hand-check.jsonl",
        planted_in("human_turns", line=1),
    )
    args = build_parser().parse_args(
        [
            "survey",
            "deepswe-leaderboard",
            "--out",
            str(options.out),
            "--refilter",
            "--tokenizer",
            "words",
        ]
    )

    with pytest.raises(SystemExit) as ended:
        args.run(args)

    said = str(ended.value)
    assert said == "survey: hand-check.jsonl:1: human_turns: list_type"
    assert str(options.out) not in said
    assert PLANTED not in said


def test_the_scrub_refusal_names_the_row_by_its_position_never_by_its_source_id() -> (
    None
):
    """A run whose source id is a path from a listing, left outside the contract by the private list, is refused by the source and the position the worker counts, the renderer's problem after it.

    The path is in no line: a source id is a stored value, which a source may build from a
    listed path.
    """

    run = Run(
        source="example",
        source_id=PLANTED_PATH,
        pillar="coding",
        session_model="example-model",
        repository=None,
        task="t",
        task_kind="k",
        language="unknown",
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="go",
                tool_calls=[],
            )
        ],
    )

    with pytest.raises(ValueError) as refused_run:
        scrubbed_run(run, (), (("example-model", ""),), "group 3 row 1")

    assert str(refused_run.value) == (
        "example: group 3 row 1: the scrub left the row outside the contract: "
        "session_model: String should have at least 1 character"
    )
    assert PLANTED_PATH not in str(refused_run.value)


@pytest.mark.parametrize(
    ("name", "data", "read", "said"),
    [
        (
            "a.json",
            b"{",
            lambda path: folder.read_json(reading(PINNED, path), path),
            "malformed JSON",
        ),
        (
            "a.json.gz",
            b"not gzip",
            lambda path: folder.read_bytes(reading(PINNED, path), path),
            "malformed or cut gzip",
        ),
        (
            "rows.jsonl",
            b"not json\n",
            lambda path: jsonl.line_blocks(reading(PINNED, path), path, ("id",)),
            "the line at byte 0: malformed JSON",
        ),
    ],
    ids=["a JSON file", "a gzip", "a JSON Lines first line"],
)
def test_a_listed_file_a_reader_refuses_is_said_by_kind_alone_outside_a_survey(
    tmp_path: Path, name: str, data: bytes, read: Callable[[str], object], said: str
) -> None:
    """The folder and JSON Lines readers once named the listed file in a parse refusal, a stored value: outside a survey the line is the kind alone, and inside one the position precedes it."""

    path = tmp_path / name
    path.write_bytes(data)

    with pytest.raises(ValueError) as refused:
        read(str(path))

    assert str(refused.value) == said


def test_a_parquet_file_lacking_a_filtered_column_is_refused_by_kind_alone(
    tmp_path: Path,
) -> None:
    """A declared field filter asks the parquet reader for a column the file lacks: the refusal once printed the stored path, now the column alone, the position the survey's."""

    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"id": ["a"]}), path)

    with pytest.raises(ValueError) as refused:
        parquet.row_groups(reading(PINNED, str(path)), str(path), ("id", "meta"))

    assert str(refused.value) == "no column meta"


def skipping_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows with the second group's left out: the defect a reader has silently, nothing said and nothing counted."""

    if group.index == 1:
        return

    yield from parquet.rows_of(boundary, group, columns, limit)


def doubling_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows each yielded twice under a listing that counts them once."""

    for row in parquet.rows_of(boundary, group, columns, limit):
        yield row
        yield row


@pytest.mark.parametrize(
    ("rows", "refusal"),
    [
        (skipping_rows, "location 1 of 1 group 1: rows unaccounted for: 2"),
        (doubling_rows, "location 1 of 1 group 0: rows beyond the listing: 2"),
    ],
    ids=["a group skipped", "every row twice"],
)
def test_a_reader_that_yields_other_than_it_listed_is_refused_by_place_and_figure_never_by_a_row(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    rows: Callable[[RowGroup, Sequence[str], int | None], Iterator[Row]],
    refusal: str,
) -> None:
    """A survey once read 65 of a parquet file's 370 rows and its funnel said nothing of the other 305.

    A reader whose read of a group yields fewer rows than it listed without a counted drop, or
    more, ends the survey by the file's position, the group and the figure, the sentence planted
    as two rows' ids nowhere in the refusal or on stderr; the same file under the parquet reader
    itself surveys whole, the positive control.
    """

    planted = rows_of(PINNED, ISSUES.name)
    planted[0]["trajectory_id"] = PLANTED
    planted[2]["trajectory_id"] = PLANTED
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.Table.from_pylist(planted), path, row_group_size=ROW_GROUP_SIZE)
    options = options_of(PINNED, ISSUES.name, tmp_path)
    source = replace(options.source, entries=(FileEntry(path=str(path)),))
    broken = replace(
        options, source=replace(source, reader=Reader(parquet.READER.groups, rows))
    )

    refused(lambda: survey(broken), refusal)

    said = capsys.readouterr()
    assert PLANTED not in said.err + said.out
    assert str(path) not in said.err + said.out

    (tmp_path / "whole").mkdir()
    whole = replace(options_of(PINNED, ISSUES.name, tmp_path / "whole"), source=source)
    funnel = survey(whole)

    assert (funnel.runs_in, funnel.excluded) == (len(planted), {})


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_every_source_s_planning_lines_name_no_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """The planner hands every adapter its location in canonical, absolute form, and planning lines once printed it after `under`, one adapter per review round.

    Over the whole registry, a plan's lines say counts and kinds alone, so a leaking adapter is red
    here by construction.
    """

    options = options_of(PINNED, name, tmp_path)
    monkeypatch.chdir(tmp_path)
    relative = tuple(
        entry.model_copy(update={"path": os.path.relpath(entry.path, tmp_path)})
        for entry in options.source.entries
    )

    planned(replace(options.source, entries=relative), 0)

    err = capsys.readouterr().err
    assert str(tmp_path) not in err
    assert " under " not in err


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_every_source_refuses_a_filtered_column_it_lacks_by_position_never_by_location(
    tmp_path: Path, name: str
) -> None:
    """A declared field filter asks every reader for a column the files may lack, and the refusal once printed the planner's canonical location in five adapters.

    Over the whole registry, it names the location's position, or the document's or group's among
    the files listed, and the kind.
    """

    options = options_of(PINNED, name, tmp_path)
    source = declared(
        options.source,
        subsets=tuple(options.source.subsets),
        field_filters={**dict(options.source.field_filters), "zzz": [1]},
        skip_files=tuple(options.source.skip_files),
        declared_model=options.source.declared_model,
    )

    with pytest.raises(ValueError) as refused:
        planned(source, 0)

    said = str(refused.value)
    assert re.match(r"^(location \d+ of \d+|document \d+|group \d+)\b", said), said
    assert "no column zzz" in said
    assert str(tmp_path) not in said


def test_a_position_of_any_integer_kind_places_and_a_text_never_does(
    tmp_path: Path,
) -> None:
    """Two parquet sources once died out of a worker on `a row's position is an int, never its id`: placed() admitted the Python int alone, so an integer of another kind handed as the row's position was refused like an id.

    Any integer places through its __index__, a numpy scalar and an Arrow scalar included, the
    row-group reader itself hands Python ints and Python group indexes, and a text where a
    position belongs is still refused by the same line, now a row's refusal the survey folds
    and names by the row instead of a bare TypeError out of a worker: the guard against an id
    stays.
    """

    assert placed(numpy.int64(74), "x") == "row 74: x"
    assert placed(pa.scalar(74, pa.int64()), "x") == "row 74: x"
    assert placed(74, "x") == "row 74: x"
    with pytest.raises(
        RowShapeError, match=r"^a row's position is an int, never its id$"
    ):
        placed("run-74", "x")

    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"n": [1, 2, 3]}), path)
    groups = parquet.row_groups(reading(PINNED, str(path)), str(path), ("n",))
    rows = [
        row
        for group in groups
        for row in parquet.rows_of(reading(PINNED, group.location), group, ("n",), None)
    ]

    assert [type(group.index) for group in groups] == [int]
    assert [type(row["n"]) for row in rows] == [int, int, int]
    assert [placed(row["n"]) for row in rows] == ["row 1", "row 2", "row 3"]

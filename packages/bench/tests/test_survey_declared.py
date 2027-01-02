"""The declared part of a dataset over a hand-written folder source.

The files a skip rule names are never read, a declared subset selects its files, a field filter
admits a record before it becomes a row, a declared model reaches a run that names none and never
one that does, and funnel.json records each as declared.
"""

import errno
import json
import random
import traceback
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import ClassVar
from urllib.parse import unquote

import httpx2
import pytest
from helpers.code import CODE
from helpers.survey import HUB_COMMIT, JSONL_READER, PINNED
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.companion import (
    Companion,
    FilePrep,
    OpenerFromRepository,
)
from thirdviewbench.contracts.survey.declared import (
    Declared,
    EntryReason,
    FileEntry,
    FolderEntry,
    GlobEntry,
    IntRange,
    SourceEntry,
)
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.data.survey.rules.rules import MODEL_NOT_RECORDED
from thirdviewbench.data.survey.run import Options, planned, survey, works_of
from thirdviewbench.data.survey.sources.declared import (
    ANOTHER_REPOSITORY,
    FILE_LISTED,
    FOLDER_OPENED,
    OUTSIDE_DECLARED,
    Boundary,
    DeniedError,
    MissingError,
    OutsideDeclaredError,
    RefusedError,
    canonical,
    declaration_of,
    declared_path,
    skipped,
    subset_of,
)
from thirdviewbench.data.survey.sources.formats import hub, json_files, parquet
from thirdviewbench.data.survey.sources.formats.folder import files_under, read_bytes
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    Source,
    agentic_source,
    declared,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker.worker import read_group
from thirdviewbench.testing import location_of, reading

NAME = "example-declared"

# The columns the adapter reads: the field a filter reaches into, meta, is not among them, so the reader has to add it.
COLUMNS = ("id", "kind", "model")

# Every file of the hand-written folder, by its path under the root, with its rows' ids and the kind, model and nested turns they carry.
FILES: dict[str, list[tuple[str, str, str | None, int]]] = {
    "data/train-00000-of-00002.jsonl": [("t1", "a", None, 2), ("t2", "b", None, 3)],
    "data/train-00001-of-00002.jsonl": [("t3", "a", "model-named", 5)],
    "data/test-00000-of-00001.jsonl": [("u1", "a", None, 2)],
    "extra/kept.jsonl": [("e1", "a", None, 9)],
}

# The files a skip rule names, each written as text no JSON reader could take, so a read of one fails loudly.
SKIPPED: dict[str, str] = {
    "data/files/big.jsonl": "not json",
    "extra/skipped/part.jsonl": "not json",
    "extra/notes.workspace.jsonl": "not json",
}

# The three skip forms, one each: a path prefix, a path component anywhere, a file-name suffix.
SKIP_RULES = ("data/files/", "*/skipped/", "*.workspace.jsonl")

# The filename and the strerror an injected OS error plants, as the system and a library fill them: no refusal below carries either.
PLANTED_PATH = "/planted/path/of/the/listed/rows.jsonl"
PLANTED_TEXT = "a sentence the error planted"


def line_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per file under the folder, in path order: the adapter's listing, through the shared folder reader."""

    del columns

    return [
        RowGroup(
            path, 0, len(Path(path).read_text(encoding="utf-8").splitlines()), size
        )
        for path, size in files_under(boundary, location)
    ]


def line_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The file's rows, the asked columns alone, read by the test itself."""

    del boundary
    lines = Path(group.location).read_text(encoding="utf-8").splitlines()
    for line in lines[:limit]:
        row = json.loads(line)
        yield {column: row[column] for column in columns if column in row}


READER = Reader(groups=line_groups, rows=line_rows)


def run_of(row: Row) -> Run:
    """A coding run of the row: one tool call and a final report, so it is complete and fits its setting."""

    return Run(
        source=NAME,
        source_id=row["id"],
        pillar="coding",
        session_model=row.get("model"),
        repository=None,
        task=f"task {row['id']}",
        task_kind="example",
        language="en",
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="List the files here.",
                tool_calls=[],
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="",
                tool_calls=[ToolCall(name="ls", arguments={"path": "."})],
            ),
            Message(
                role="tool",
                kind="tool_result",
                provenance="recorded",
                text="a.txt",
                tool_calls=[],
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="Final report: one file, a.txt.",
                tool_calls=[],
            ),
        ],
    )


def written_folder(root: Path, with_skipped: bool = True) -> Path:
    """The hand-written folder under the root: every file of FILES as JSON Lines, and every file of SKIPPED as its text unless left out."""

    folder = root / "set"
    for tail, rows in FILES.items():
        path = folder / tail
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(
                json.dumps(
                    {
                        "id": raw_session_sha256,
                        "kind": kind,
                        "model": model,
                        "meta": {"turns": turns},
                    }
                )
                + "\n"
                for raw_session_sha256, kind, model, turns in rows
            ),
            encoding="utf-8",
        )

    for tail, text in SKIPPED.items() if with_skipped else ():
        path = folder / tail
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    return folder


def source_over(folder: Path) -> Source:
    """The hand-written source over the folder, nothing declared."""

    return Source(
        name=NAME,
        record=agentic_source(
            "coding", "swe", "https://example.com/declared", "CC-BY-4.0", "public"
        ),
        entries=(FolderEntry(path=str(folder)),),
        columns=COLUMNS,
        reader=READER,
        version="1",
        run_of=run_of,
        grading="none",
    )


def surveyed(source: Source, root: Path) -> tuple[Declared, dict[str, str | None]]:
    """The survey's funnel record of the declared part, and the session model of every run read by source id."""

    funnel = survey(
        Options(
            code=CODE, source=source, out=root / "out", tokenizer="words", workers=2
        )
    )
    models = {}
    for line in (
        (root / "out" / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        summary = json.loads(line)
        models[summary["source_id"]] = summary["session_model"]

    return funnel.declared, models


def test_nothing_declared_reads_every_readable_file_and_records_the_whole_set(
    tmp_path: Path,
) -> None:
    """Without a declaration the skip files would be read and fail: this pins that the hand-written folder needs the rules, and that the funnel records the whole set."""

    folder = written_folder(tmp_path)
    source = source_over(folder)

    with pytest.raises(ValueError):
        survey(
            Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
        )


def test_skip_rules_keep_the_named_files_from_being_read_and_are_recorded(
    tmp_path: Path,
) -> None:
    """Each of the three skip forms keeps its file from any read, the other files are read whole, and funnel.json carries the rules as declared."""

    folder = written_folder(tmp_path)
    source = declared(source_over(folder), skip_files=SKIP_RULES)

    recorded, models = surveyed(source, tmp_path)

    assert recorded == Declared(
        subsets=[], field_filters={}, skip_files=list(SKIP_RULES), model=None
    )
    assert sorted(models) == ["e1", "t1", "t2", "t3", "u1"]


def test_a_declared_subset_selects_its_files_by_split_name_or_component(
    tmp_path: Path,
) -> None:
    """The train subset reads the two train files and nothing else, the skipped files never opened; a subset named by a folder component reads that folder."""

    folder = written_folder(tmp_path)
    by_split = declared(source_over(folder), subsets=("train",), skip_files=SKIP_RULES)

    recorded, models = surveyed(by_split, tmp_path / "split")

    assert recorded.subsets == ["train"]
    assert sorted(models) == ["t1", "t2", "t3"]

    by_folder = declared(source_over(folder), subsets=("extra",), skip_files=SKIP_RULES)

    recorded, models = surveyed(by_folder, tmp_path / "folder")

    assert (recorded.subsets, sorted(models)) == (["extra"], ["e1"])


@pytest.mark.parametrize(
    ("filters", "kept"),
    [
        ({"kind": ["a"]}, ["e1", "t1", "t3", "u1"]),
        ({"meta.turns": [2, 3]}, ["t1", "t2", "u1"]),
        ({"meta.turns": {"min": 3, "max": 9}}, ["e1", "t2", "t3"]),
        ({"kind": ["b"], "meta.turns": {"min": 3, "max": 3}}, ["t2"]),
    ],
    ids=[
        "a list of strings",
        "a list of ints",
        "a range",
        "two filters",
    ],
)
def test_field_filters_admit_a_record_before_it_becomes_a_row_and_are_recorded(
    tmp_path: Path, filters: dict[str, object], kept: list[str]
) -> None:
    """A record outside the filter never reaches the adapter, a dotted name reaches into a nested mapping the adapter does not read, and the funnel records the filters as declared."""

    folder = written_folder(tmp_path)
    source = declared(source_over(folder), field_filters=filters, skip_files=SKIP_RULES)

    recorded, models = surveyed(source, tmp_path)

    assert recorded.model_dump()["field_filters"] == filters
    assert sorted(models) == kept


def test_a_filter_on_a_field_the_records_lack_is_refused_by_position_never_a_silent_drop(
    tmp_path: Path,
) -> None:
    """A declared filter on a field no record holds once emptied the survey in silence; the filter refuses the first row lacking the field by its group and row, so a misspelt field name stops the run.

    A row outside the filter's values is still dropped, the cases above.
    """

    folder = written_folder(tmp_path)
    source = declared(
        source_over(folder), field_filters={"missing": ["a"]}, skip_files=SKIP_RULES
    )

    with pytest.raises(RowShapeError, match=r"^group 0 row 0: no field missing$"):
        surveyed(source, tmp_path)


def test_a_declared_model_reaches_a_run_naming_none_and_never_one_naming_its_own(
    tmp_path: Path,
) -> None:
    """One declared name fills every run without a model, marked declared and clear of the not-recorded problem; the run whose record names its model keeps it."""

    folder = written_folder(tmp_path)
    source = declared(
        source_over(folder), skip_files=SKIP_RULES, declared_model="model-declared"
    )

    recorded, models = surveyed(source, tmp_path)
    summaries = [
        json.loads(line)
        for line in (tmp_path / "out" / "summaries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert recorded.model == "model-declared"
    assert models == {
        "e1": "model-declared",
        "t1": "model-declared",
        "t2": "model-declared",
        "t3": "model-named",
        "u1": "model-declared",
    }
    assert {s["source_id"]: s["model_declared"] for s in summaries} == {
        "e1": True,
        "t1": True,
        "t2": True,
        "t3": False,
        "u1": True,
    }
    assert all(MODEL_NOT_RECORDED not in s["problems"] for s in summaries)


def test_a_model_declared_per_subset_is_picked_by_the_file_s_subset(
    tmp_path: Path,
) -> None:
    """A mapping gives the train files one name and the test file another; a file in no named subset keeps the not-recorded problem."""

    folder = written_folder(tmp_path)
    source = declared(
        source_over(folder),
        skip_files=SKIP_RULES,
        declared_model={"train": "model-train", "test": "model-test"},
    )

    recorded, models = surveyed(source, tmp_path)
    summaries = {
        json.loads(line)["source_id"]: json.loads(line)
        for line in (tmp_path / "out" / "summaries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    }

    assert recorded.model == {"train": "model-train", "test": "model-test"}
    assert models == {
        "e1": None,
        "t1": "model-train",
        "t2": "model-train",
        "t3": "model-named",
        "u1": "model-test",
    }
    assert MODEL_NOT_RECORDED in summaries["e1"]["problems"]
    assert summaries["e1"]["model_declared"] is False


@pytest.mark.parametrize(
    ("path", "rules", "is_file", "is_skipped"),
    [
        ("data/files/big.parquet", ("data/files/",), True, True),
        ("data/filesystem/x.parquet", ("data/files/",), True, False),
        ("a/b/files/c.parquet", ("*/files/",), True, True),
        ("files/c.parquet", ("*/files/",), True, True),
        ("a/profiles/c.parquet", ("*/files/",), True, False),
        ("a/files", ("*/files/",), True, False),
        ("a/files", ("*/files/",), False, True),
        ("a/b.workspace.tar.gz", ("*.workspace.tar.gz",), True, True),
        ("a/b.tar.gz", ("*.workspace.tar.gz",), True, False),
        ("a/b.workspace.tar.gz", ("*.workspace.tar.gz",), False, False),
        ("data/files", ("data/files/",), False, True),
    ],
    ids=[
        "prefix names the file",
        "prefix is whole components",
        "component anywhere above a file",
        "component at the root",
        "component is whole",
        "a file named like the component is no folder",
        "the folder of the component's name",
        "suffix names the file",
        "suffix is whole",
        "a suffix names no folder",
        "prefix names the folder itself",
    ],
)
def test_each_skip_form_reads_whole_components_or_the_whole_suffix(
    path: str, rules: tuple[str, ...], is_file: bool, is_skipped: bool
) -> None:
    """A prefix matches whole path components, a component form a folder of the name and never a file named like it, a suffix a file's ending and never a folder, none of them a partial word."""

    assert skipped(path, rules, is_file) is is_skipped


@pytest.mark.parametrize(
    "filters",
    [
        {"kind": [True]},
        {"kind": ["1", 1.5]},
        {"meta.turns": {"min": True, "max": 2}},
        {"meta.turns": {"min": "1", "max": 2}},
    ],
    ids=[
        "a bool in a list",
        "a float in a list",
        "a bool as min",
        "a numeral in quotes as min",
    ],
)
def test_a_filter_s_ints_are_strict_at_declaration_time(
    filters: dict[str, object],
) -> None:
    """A bool or a numeral in quotes written where an int belongs would coerce to an int and admit rows by a value the registry never wrote: the declaration is refused before any read."""

    with pytest.raises(RefusalError):
        declared(SOURCES["deepswe-leaderboard"], field_filters=filters)


@pytest.mark.parametrize(
    ("location", "path"),
    [
        (
            "hf://datasets/example-org/example-set@0123456789abcdef0123456789abcdef01234567/data/train.parquet",
            "data/train.parquet",
        ),
        ("/root/set/data/train.parquet", "data/train.parquet"),
        ("/root/set//data/./train.parquet", "data/train.parquet"),
        ("/elsewhere/train.parquet", None),
    ],
    ids=[
        "a hub path in its repository",
        "a disk path under its root",
        "a disk path under its root, spelled with a dot and a doubled slash",
        "a disk path outside the root",
    ],
)
def test_a_rule_reads_a_hub_path_in_its_repository_and_a_disk_path_under_its_root(
    location: str, path: str | None
) -> None:
    """The same rule names the same file on the hub and in the hand-written folder, since both are read relative to their root, whatever the spelling; a disk path outside the root has no declared path, so nothing admits it."""

    assert declared_path(location, "/root/set") == path


def test_a_subset_is_a_component_or_the_split_before_a_dash_or_a_dot() -> None:
    """A config folder and a split file name both select, a name inside another word does not."""

    assert subset_of("default/train-00000-of-00001.parquet", ("train",)) == "train"
    assert subset_of("data/test.parquet", ("test",)) == "test"
    assert subset_of("data/training-00000.parquet", ("train",)) is None
    assert subset_of("train/part.parquet", ("train",)) == "train"


def test_a_filter_admits_by_kind_so_a_bool_is_no_int_and_a_missing_step_is_refused() -> (
    None
):
    """True is not the int 1, a string "2" is not the int 2, and a path through a value that is no mapping is a field the row lacks: refused by the field's name, never a silent drop.

    A mismatch names the filter the row is outside, the survey's kind for the counted drop.
    """

    source = declared(
        SOURCES["deepswe-leaderboard"],
        field_filters={"meta.turns": IntRange(min=1, max=2), "kind": ["a", 1]},
    )
    boundary = Boundary.of(source)
    assert boundary.refusing_filter({"meta": {"turns": 1}, "kind": "a"}) is None
    assert boundary.refusing_filter({"meta": {"turns": 1}, "kind": 1}) is None
    assert (
        boundary.refusing_filter({"meta": {"turns": True}, "kind": "a"}) == "meta.turns"
    )
    assert (
        boundary.refusing_filter({"meta": {"turns": "2"}, "kind": "a"}) == "meta.turns"
    )
    assert boundary.refusing_filter({"meta": {"turns": 1}, "kind": True}) == "kind"
    with pytest.raises(RowShapeError, match=r"^no field meta\.turns$"):
        boundary.refusing_filter({"meta": "turns", "kind": "a"})
    with pytest.raises(RowShapeError, match=r"^no field kind$"):
        boundary.refusing_filter({"meta": {"turns": 1}})


def test_a_missing_filtered_field_is_refused_before_any_other_filter_s_mismatch_in_either_order() -> (
    None
):
    """Two filters in either order: a row that mismatches the first and lacks the second is refused for the lack, never dropped on the mismatch, so a missing field is never hidden behind another filter.

    A row outside both is named by the first in the declaration's order.
    """

    first = declared(
        SOURCES["deepswe-leaderboard"],
        field_filters={"meta.turns": IntRange(min=1, max=2), "kind": ["a"]},
    )
    second = declared(
        SOURCES["deepswe-leaderboard"],
        field_filters={"kind": ["a"], "meta.turns": IntRange(min=1, max=2)},
    )

    by_first = Boundary.of(first)
    by_second = Boundary.of(second)
    with pytest.raises(RowShapeError, match=r"^no field kind$"):
        by_first.refusing_filter({"meta": {"turns": 9}})
    with pytest.raises(RowShapeError, match=r"^no field meta\.turns$"):
        by_second.refusing_filter({"kind": "z"})
    assert by_first.refusing_filter({"meta": {"turns": 9}, "kind": "a"}) == "meta.turns"
    assert by_first.refusing_filter({"meta": {"turns": 9}, "kind": "z"}) == "meta.turns"
    assert by_second.refusing_filter({"meta": {"turns": 9}, "kind": "z"}) == "kind"


class TreeOnlyClient:
    """A stand-in for the process's hub client: the tree API answered from a hand-written listing by folder, every other request refused, since a request for a location's bytes is the very thing the admission check must come before."""

    listing: ClassVar[dict[str, list[dict[str, object]]]] = {}
    asked: ClassVar[list[str]] = []

    def stream(self, method: str, url: str, headers: dict[str, str]) -> object:
        del method, headers
        if "/tree/" not in url:
            raise AssertionError(
                f"a request for the bytes of an excluded location: {url}"
            )

        type(self).asked.append(url)
        tail = url.split("/tree/", 1)[1].split("?", 1)[0]
        folder = unquote(tail.split("/", 1)[1]) if "/" in tail else ""
        entries = type(self).listing.get(folder, [])

        return nullcontext(
            httpx2.Response(200, json=entries, request=httpx2.Request("GET", url))
        )


def entry(path: str, kind: str) -> dict[str, object]:
    return {"path": path, "type": kind, "oid": "0" * 40, "size": 12}


def test_a_hub_folder_named_by_a_subset_is_admitted_as_a_folder_and_its_files_by_the_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A train subset whose rows sit in a train/ folder once excluded the folder itself, since the planner read every location as a file, and then asked the listing above a location to tell a folder from a file.

    A folder is a folder by the kind its entry states, admitted by the folder rules with no
    request made, and the files under it pass the subset.
    """

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    TreeOnlyClient.listing = {
        "": [entry("train", "directory"), entry("raw", "directory")],
        "raw": [entry("raw/jobs", "directory")],
    }
    TreeOnlyClient.asked = []
    monkeypatch.setattr(hub, "hub_client", TreeOnlyClient)
    boundary = Boundary.of(
        declared(source_over(written_folder(tmp_path)), subsets=("train",))
    )

    assert boundary.admits(f"{repository}/train", is_file=False) is True
    assert boundary.admits(f"{repository}/train/train.jsonl", is_file=True) is True
    assert boundary.admits(f"{repository}/test/test.jsonl", is_file=True) is False
    assert boundary.admits(f"{repository}/raw/jobs", is_file=False) is True
    assert TreeOnlyClient.asked == []


def test_a_hub_folder_under_a_dotted_parent_is_a_folder_by_its_stated_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hub folder under a parent with a dot in its name, v1.0/train, was once a file by that dot, so a train subset filtered the folder out before any listing.

    It is a folder by the kind its entry states, and a file under it is judged by its folders,
    neither with any request.
    """

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    TreeOnlyClient.listing = {
        "": [entry("v1.0", "directory")],
        "v1.0": [entry("v1.0/train", "directory"), entry("v1.0/test", "directory")],
        "v1.0/test": [entry("v1.0/test/README", "file")],
    }
    TreeOnlyClient.asked = []
    monkeypatch.setattr(hub, "hub_client", TreeOnlyClient)
    boundary = Boundary.of(
        declared(source_over(tmp_path / "unused"), subsets=("train",))
    )

    assert boundary.admits(f"{repository}/v1.0/train", is_file=False) is True
    assert boundary.admits(f"{repository}/v1.0/train/README", is_file=True) is True
    assert boundary.admits(f"{repository}/v1.0/test/README", is_file=True) is False
    assert TreeOnlyClient.asked == []


def explicit_files(root: Path) -> tuple[FileEntry, ...]:
    """Three explicit JSON Lines files under the root as file entries: a train and a test file of one row each, and a workspace file that is no JSON."""

    (root / "data").mkdir(parents=True)
    train = root / "data" / "train-00000-of-00001.jsonl"
    test = root / "data" / "test-00000-of-00001.jsonl"
    notes = root / "notes.workspace.jsonl"
    train.write_text(json.dumps({"id": "t1", "kind": "a", "model": None}) + "\n")
    test.write_text(json.dumps({"id": "u1", "kind": "a", "model": None}) + "\n")
    notes.write_text("not json\n")

    return tuple(FileEntry(path=str(file)) for file in (train, test, notes))


@pytest.mark.parametrize(
    ("subsets", "skip_files", "kept"),
    [
        (("train",), ("*.workspace.jsonl",), ["t1"]),
        ((), ("*.workspace.jsonl",), ["t1", "u1"]),
        (("train",), (), ["t1"]),
    ],
    ids=["a subset and a suffix rule", "a suffix rule alone", "a subset alone"],
)
def test_explicit_disk_files_pass_the_subset_and_the_skip_rules(
    tmp_path: Path,
    subsets: tuple[str, ...],
    skip_files: tuple[str, ...],
    kept: list[str],
) -> None:
    """Every explicit disk file once became an always-admitted root, so a subset and a suffix rule were both bypassed: the declaration gates every path a reader opens, explicit files included."""

    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=explicit_files(tmp_path),
            reader=JSONL_READER,
        ),
        subsets=subsets,
        skip_files=skip_files,
    )

    recorded, models = surveyed(source, tmp_path)

    assert sorted(models) == kept
    assert (recorded.subsets, recorded.skip_files) == (list(subsets), list(skip_files))


def test_a_read_of_a_listed_child_passes_the_declaration(tmp_path: Path) -> None:
    """The folder reader applied the declaration to listings alone while an adapter reads named files inside a run directly.

    A skip rule still fetched the excluded file and a subset naming one run still read both. Every
    read of a listed child passes the declaration.
    """

    tree = location_of(PINNED, "deepswe-leaderboard", tmp_path)
    source = replace(
        SOURCES["deepswe-leaderboard"], entries=(FolderEntry(path=str(tree)),)
    )
    task_1 = tree / "example-job" / "example-task-1"
    task_2 = tree / "example-job" / "example-task-2"
    no_verifier = Boundary.of(declared(source, skip_files=("*/verifier/",)))
    assert read_bytes(no_verifier, str(task_1 / "result.json")).startswith(b"{")
    with pytest.raises(FileNotFoundError):
        read_bytes(no_verifier, str(task_1 / "verifier" / "reward.txt"))

    no_text = Boundary.of(declared(source, skip_files=("*.txt",)))
    with pytest.raises(FileNotFoundError):
        read_bytes(no_text, str(task_1 / "verifier" / "reward.txt"))

    one_task = Boundary.of(declared(source, subsets=("example-task-2",)))
    with pytest.raises(FileNotFoundError):
        read_bytes(one_task, str(task_1 / "result.json"))
    assert read_bytes(one_task, str(task_2 / "result.json")).startswith(b"{")

    funnel = survey(
        Options(
            code=CODE,
            source=declared(source, subsets=("example-task-2",)),
            out=tmp_path / "out",
            tokenizer="words",
            workers=2,
        )
    )

    assert funnel.runs_in == 1


def test_an_empty_documents_selection_plans_no_unit_and_no_crash(
    tmp_path: Path,
) -> None:
    """A documents glob whose one file a skip rule excludes once left an empty list that the planner indexed: an empty selection plans zero units, zero runs in, the outputs written."""

    (tmp_path / "doc-1.json").write_text(
        json.dumps({"id": "d1", "kind": "a", "model": None}), encoding="utf-8"
    )
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(GlobEntry(path=str(tmp_path / "doc-*.json")),),
            reader=json_files.DOCUMENTS,
        ),
        skip_files=("*.json",),
    )

    funnel = survey(
        Options(
            code=CODE, source=source, out=tmp_path / "out", tokenizer="words", workers=2
        )
    )

    assert (funnel.runs_in, funnel.row_groups_listed) == (0, 0)
    assert (tmp_path / "out" / "funnel.json").exists()


def test_a_survey_leaves_no_declaration_behind_for_the_next_one(tmp_path: Path) -> None:
    """A survey under a declaration once left it as the process's state, so the next read in the process, declaring nothing, ran under rules it never made.

    Each survey builds its own boundary and no read happens outside one: after a declared
    survey, a reader's own listing of the same folder through a boundary declaring nothing and
    an undeclared survey over it both read everything.
    """

    folder = written_folder(tmp_path, with_skipped=False)
    declared_run = survey(
        Options(
            code=CODE,
            source=declared(source_over(folder), skip_files=("*.jsonl",)),
            out=tmp_path / "declared",
            tokenizer="words",
            workers=2,
        )
    )

    listed_after = files_under(reading(PINNED, folders=[str(folder)]), str(folder))
    groups_after = source_over(folder).reader.groups(
        Boundary.of(source_over(folder)), str(folder), COLUMNS
    )
    undeclared_run = survey(
        Options(
            code=CODE,
            source=source_over(folder),
            out=tmp_path / "undeclared",
            tokenizer="words",
            workers=2,
        )
    )

    assert declared_run.runs_in == 0
    assert (len(listed_after), len(groups_after), undeclared_run.runs_in) == (4, 4, 5)


def split_files(root: Path) -> tuple[str, str, str]:
    """A train and a test folder under the root, a row file in each, and a file under train/files/ that is no JSON."""

    (root / "train" / "files").mkdir(parents=True)
    (root / "test").mkdir(parents=True)
    train = root / "train" / "row.jsonl"
    test = root / "test" / "row.jsonl"
    big = root / "train" / "files" / "big.jsonl"
    train.write_text(json.dumps({"id": "t1", "kind": "a", "model": None}) + "\n")
    test.write_text(json.dumps({"id": "u1", "kind": "a", "model": None}) + "\n")
    big.write_text("not json\n")

    return str(train), str(test), str(big)


def test_explicit_disk_files_keep_their_parents_for_the_component_and_subset_rules(
    tmp_path: Path,
) -> None:
    """Explicit disk files once lost every parent component, so a component rule never named train/files/big and a train subset planned nothing: the path is read under the files' common folder, as the same tree under one root is."""

    train, test, big = split_files(tmp_path)
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(FileEntry(path=train), FileEntry(path=big), FileEntry(path=test)),
            reader=JSONL_READER,
        ),
        subsets=("train",),
        skip_files=("*/files/",),
    )

    recorded, models = surveyed(source, tmp_path)

    assert sorted(models) == ["t1"]
    assert (recorded.subsets, recorded.skip_files) == (["train"], ["*/files/"])


def test_separate_folder_roots_keep_the_split_name_for_the_subset(
    tmp_path: Path,
) -> None:
    """A train and a test folder named as two locations once had the split name stripped as each folder's root, so a train subset planned nothing: the folders are read under their common folder."""

    split_files(tmp_path)
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(
                FolderEntry(path=str(tmp_path / "train")),
                FolderEntry(path=str(tmp_path / "test")),
            ),
        ),
        subsets=("train",),
        skip_files=("*/files/",),
    )

    recorded, models = surveyed(source, tmp_path)

    assert sorted(models) == ["t1"]
    assert recorded.subsets == ["train"]


def test_an_extensionless_file_is_read_under_the_subset_wherever_it_sits(
    tmp_path: Path,
) -> None:
    """A file with no suffix is a file whatever its name: on the hub the README under test is refused and the one under train admitted, each by the folder above it, and on disk the survey of the two folders reads the train README alone."""

    folder = tmp_path / "set"
    for split in ("train", "test"):
        (folder / split).mkdir(parents=True)
        (folder / split / "README").write_text(
            json.dumps({"id": f"{split}-readme", "kind": "a", "model": None}) + "\n"
        )
    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    boundary = Boundary.of(declared(source_over(folder), subsets=("train",)))
    assert boundary.admits(f"{repository}/test/README", is_file=True) is False
    assert boundary.admits(f"{repository}/train/README", is_file=True) is True

    recorded, models = surveyed(
        declared(source_over(folder), subsets=("train",)), tmp_path
    )

    assert (recorded.subsets, sorted(models)) == (["train"], ["train-readme"])


def aside_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The file's rows after a read of the notes file beside it through the folder reader, as an adapter reading a named sibling without catching would: a module-level function, so a worker can unpickle it."""

    read_bytes(boundary, f"{group.location.rsplit('/', 1)[0]}/notes.txt")
    yield from line_rows(boundary, group, columns, limit)


# The folder reader with the aside read: what an adapter that reads a sibling file by name without catching does.
ASIDE_READER = Reader(groups=line_groups, rows=aside_rows)


def test_a_read_the_declaration_refuses_names_no_path_even_through_an_adapter_that_does_not_catch(
    tmp_path: Path,
) -> None:
    """The folder reader's refusal of a read outside the declared part once carried the listed path in its text, which any adapter reading a sibling file without catching would print: the refusal names the kind alone, raw and through the survey."""

    folder = written_folder(tmp_path, with_skipped=False)
    (folder / "data" / "notes.txt").write_text("aside\n", encoding="utf-8")
    (folder / "extra" / "notes.txt").write_text("aside\n", encoding="utf-8")
    source = declared(source_over(folder), skip_files=("*.txt",))

    with pytest.raises(FileNotFoundError) as raw:
        read_bytes(Boundary.of(source), str(folder / "data" / "notes.txt"))

    assert "outside the declared part" in str(raw.value)
    assert str(folder) not in str(raw.value) and "notes.txt" not in str(raw.value)

    with pytest.raises(OSError) as surveyed_refusal:
        survey(
            Options(
                code=CODE,
                source=replace(source, reader=ASIDE_READER),
                out=tmp_path / "out",
                tokenizer="words",
                workers=2,
            )
        )

    assert str(surveyed_refusal.value).startswith("group 0 row 0: ")
    assert "outside the declared part" in str(surveyed_refusal.value)
    assert str(folder) not in str(surveyed_refusal.value)
    assert "notes.txt" not in str(surveyed_refusal.value)


@pytest.mark.parametrize(
    ("error", "kind", "like"),
    [
        (
            OSError(errno.EIO, PLANTED_TEXT, PLANTED_PATH),
            "Input/output error",
            RefusedError,
        ),
        (
            OSError(errno.EACCES, PLANTED_TEXT, PLANTED_PATH),
            "Permission denied",
            DeniedError,
        ),
        (
            FileNotFoundError(errno.ENOENT, PLANTED_TEXT, PLANTED_PATH),
            "missing",
            MissingError,
        ),
    ],
    ids=["an input-output error", "a denied read", "a missing file"],
)
def test_a_failure_inside_the_boundary_is_said_by_position_and_the_errnos_kind_never_by_its_text(
    tmp_path: Path, error: OSError, kind: str, like: type[RefusedError]
) -> None:
    """An OS error at a listed file was said as `unreadable` whatever its errno, one word for a denied read and a failing disk: the boundary says the position and the errno's words, as why() renders them, in the class the error's own picks.

    The error's strerror and filename, both planted, reach no line: a listed path is a stored
    value, and a library may fill strerror with one.
    """

    folder = written_folder(tmp_path)
    location = str(folder / "data" / "test-00000-of-00001.jsonl")
    assert PLANTED_TEXT in str(error) and PLANTED_PATH in str(error)
    boundary = Boundary.of(source_over(folder))

    with (
        boundary.positioned("group 0 row 1"),
        pytest.raises(RefusedError) as refused,
        boundary.gate(location, is_file=True),
    ):
        raise error

    assert type(refused.value) is like
    assert (str(refused.value), refused.value.kind) == (f"group 0 row 1: {kind}", kind)
    assert PLANTED_TEXT not in str(refused.value)
    assert PLANTED_PATH not in str(refused.value)


@pytest.mark.parametrize("by", ["explicit files", "two folders"])
def test_relative_disk_paths_keep_the_split_and_the_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """Relative disk paths under separate roots once had an empty common root, and the basename fallback lost the split and the component, so `*/files/` named nothing and a train subset planned nothing.

    Every disk path is resolved against the process's folder, which is then the common root.
    """

    split_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    if by == "explicit files":
        files: tuple[str, ...] = (
            "train/row.jsonl",
            "train/files/big.jsonl",
            "test/row.jsonl",
        )
        base = replace(
            source_over(tmp_path / "unused"),
            entries=tuple(FileEntry(path=file) for file in files),
            reader=JSONL_READER,
        )
    else:
        base = replace(
            source_over(tmp_path / "unused"),
            entries=(FolderEntry(path="train"), FolderEntry(path="test")),
        )
    source = declared(base, subsets=("train",), skip_files=("*/files/",))

    root = str(tmp_path.resolve())
    assert declaration_of(source).root == root
    assert (
        declared_path(canonical("./train/files/skip.json"), root)
        == "train/files/skip.json"
    )

    recorded, models = surveyed(source, tmp_path)

    assert sorted(models) == ["t1"]
    assert recorded.subsets == ["train"]


def test_an_explicit_file_entry_is_judged_by_its_stated_kind_with_no_listing_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The planner once read an explicit extensionless hub file as a listing and the JSON reader probed its size before any admission check; later it asked the listing above an explicit file for its kind, one tree request per excluded file.

    Admission comes first and reads the entry's stated kind: two explicit file entries outside
    the subset are planned as nothing, and the plan makes no request at all.
    """

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    TreeOnlyClient.listing = {
        "": [entry("train", "directory"), entry("test", "directory")],
        "test": [entry("test/README", "file")],
        "eval": [entry("eval/README", "file")],
    }
    TreeOnlyClient.asked = []
    monkeypatch.setattr(hub, "hub_client", TreeOnlyClient)
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(
                FileEntry(path=f"{repository}/test/README"),
                FileEntry(path=f"{repository}/eval/README"),
            ),
            reader=json_files.DOCUMENTS,
        ),
        subsets=("train",),
    )
    boundary = Boundary.of(source)

    plan = planned(source, 0)

    assert boundary.admits(f"{repository}/test/README", is_file=True) is False
    assert boundary.admits(f"{repository}/train/README", is_file=True) is True
    assert boundary.admits(f"{repository}/train", is_file=False) is True
    assert json_files.listed(boundary, f"{repository}/test/README") == []
    assert (plan.units, TreeOnlyClient.asked) == ([], [])


class DenyingTreeClient(TreeOnlyClient):
    """The stand-in hub whose every request is refused with a 403: the listing a glob entry's folder asks for."""

    def stream(self, method: str, url: str, headers: dict[str, str]) -> object:
        del method, headers
        request = httpx2.Request("GET", url)
        response = httpx2.Response(403, request=request)
        raise httpx2.HTTPStatusError("denied", request=request, response=response)


def test_a_denied_listing_is_said_by_position_and_status_never_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing the hub refuses once reached the survey's line through the hub's retry wrapper alone, with the dataset path and its commit in it, stored values.

    The survey says the entry's position and the status alone.
    """

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    monkeypatch.setattr(hub, "hub_client", DenyingTreeClient)
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(
                GlobEntry(path=f"{repository}/train/*.json"),
                FileEntry(path=f"{repository}/train/README"),
            ),
            reader=json_files.DOCUMENTS,
        ),
        subsets=("train",),
    )

    with pytest.raises(OSError) as refused:
        survey(
            Options(
                code=CODE,
                source=source,
                out=tmp_path / "out",
                tokenizer="words",
                workers=2,
            )
        )

    assert str(refused.value) == "location 1 of 2: HTTP 403"


@pytest.mark.parametrize(
    "prefix",
    ["./", "./set/"],
    ids=["dot-slash files under separate roots", "dot-slash files under one folder"],
)
def test_dot_slash_disk_paths_apply_the_prefix_rule_and_the_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """Explicit `./train/row.jsonl`-style paths once read the file a prefix rule names and, under one `./set/` folder, planned nothing for the train subset, since the root came from the normalised paths and the rules read the typed ones.

    Every path is normalised once, and t1 alone is read.
    """

    base = tmp_path if prefix == "./" else tmp_path / "set"
    for tail, raw_session_sha256 in (
        ("train/row.jsonl", "t1"),
        ("train/files/skip.jsonl", "skip"),
        ("test/row.jsonl", "u1"),
    ):
        (base / tail).parent.mkdir(parents=True, exist_ok=True)
        (base / tail).write_text(
            json.dumps({"id": raw_session_sha256, "kind": "a", "model": None}) + "\n"
        )
    monkeypatch.chdir(tmp_path)
    files = tuple(
        f"{prefix}{tail}"
        for tail in ("train/row.jsonl", "train/files/skip.jsonl", "test/row.jsonl")
    )
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=tuple(FileEntry(path=file) for file in files),
            reader=JSONL_READER,
        ),
        subsets=("train",),
        skip_files=("train/files/",),
    )

    recorded, models = surveyed(source, tmp_path)

    assert (recorded.skip_files, sorted(models)) == (["train/files/"], ["t1"])


def test_a_dot_segment_in_a_hub_path_cannot_pass_a_prefix_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`./train/files/row.json` and `train/./files/row.json` once passed the rule `train/files/` refused `train/files/row.json`, and the client then stripped the dot segment and fetched the excluded file.

    Every spelling is admitted as its canonical path, with no request.
    """

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    TreeOnlyClient.listing = {}
    TreeOnlyClient.asked = []
    monkeypatch.setattr(hub, "hub_client", TreeOnlyClient)
    source = declared(source_over(tmp_path / "unused"), skip_files=("train/files/",))

    boundary = Boundary.of(source)
    answers = [
        boundary.admits(f"{repository}/{spelling}", is_file=True)
        for spelling in (
            "train/files/row.json",
            "./train/files/row.json",
            "train/./files/row.json",
            "train//files/row.json",
            "train/files/row.json/",
        )
    ]

    assert answers == [False] * 5
    assert TreeOnlyClient.asked == []


@pytest.mark.parametrize("rule", ["./train/files/", "train//files/", "train/./files/"])
def test_a_prefix_rule_in_any_spelling_excludes_what_its_canonical_form_does(
    tmp_path: Path, rule: str
) -> None:
    """The declaration once kept a prefix rule as typed while folding the locations, so `./train/files/` and `train//files/` excluded nothing: a rule is read in the one canonical form too."""

    train, _, big = split_files(tmp_path)
    boundary = Boundary.of(declared(source_over(tmp_path), skip_files=(rule,)))

    assert boundary.admits(big, is_file=True) is False
    assert boundary.admits(train, is_file=True) is True


def test_the_absolute_spelling_of_an_excluded_relative_file_is_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative locations under no common folder once read their rules against the relative path alone, so the absolute spelling of an excluded file passed and read_bytes returned its bytes: every disk path is resolved once against the process's folder."""

    split_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    files = ("train/row.jsonl", "train/files/big.jsonl", "test/row.jsonl")
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=tuple(FileEntry(path=file) for file in files),
            reader=JSONL_READER,
        ),
        skip_files=("train/files/",),
    )
    absolute = str((tmp_path / "train" / "files" / "big.jsonl").resolve())
    boundary = Boundary.of(source)

    assert boundary.admits("train/files/big.jsonl", is_file=True) is False
    assert boundary.admits(absolute, is_file=True) is False
    with pytest.raises(FileNotFoundError, match="outside the declared part"):
        read_bytes(boundary, absolute)


# The property's seed and how many spellings of each path it picks.
SPELLING_SEED = 7
SPELLINGS = 64

# The paths the property spells, each with the answer its canonical spelling gets under subsets=("train",) and skip_files=("train/files/",).
SPELLED = {
    "train/row.json": True,
    "train/files/row.json": False,
    "test/row.json": False,
}


def respelled(path: str, picks: random.Random) -> str:
    """One spelling of the path that names the same file: dot segments, doubled separators after the first part and a trailing slash, one to three of them at places the picks choose."""

    parts = path.split("/")
    for _ in range(picks.randint(1, 3)):
        change = picks.choice(("dot", "double", "dot-double", "tail"))
        if change == "dot":
            parts.insert(picks.randrange(len(parts)), ".")
        elif change == "double":
            parts.insert(picks.randrange(1, len(parts)), "")
        elif change == "dot-double":
            at = picks.randrange(1, len(parts))
            parts[at:at] = ["", "."]
        elif parts[-1] != "":
            parts.append("")

    return "/".join(parts)


@pytest.mark.parametrize(
    "rule", ["train/files/", "./train/files/", "train//files/", "train/./files/"]
)
def test_every_spelling_of_a_path_is_admitted_as_its_canonical_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    """Admission once differed by spelling, on disk and on the hub, and the hub client re-folded what admission had passed.

    For a seeded pick of spellings of each path, the answer is the canonical spelling's, the rule
    in any spelling, and the hub is asked nothing.
    """

    picks = random.Random(SPELLING_SEED)
    for path in SPELLED:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    TreeOnlyClient.listing = {
        "": [entry("train", "directory"), entry("test", "directory")],
        "test": [entry("test/row.json", "file")],
        "train": [entry("train/row.json", "file"), entry("train/files", "directory")],
    }
    TreeOnlyClient.asked = []
    monkeypatch.setattr(hub, "hub_client", TreeOnlyClient)
    on_disk = Boundary.of(
        declared(
            replace(
                source_over(tmp_path / "unused"),
                entries=tuple(FileEntry(path=path) for path in SPELLED),
            ),
            subsets=("train",),
            skip_files=(rule,),
        )
    )
    on_hub = Boundary.of(
        declared(
            replace(
                source_over(tmp_path / "unused"),
                entries=tuple(
                    FileEntry(path=f"{repository}/{path}") for path in SPELLED
                ),
            ),
            subsets=("train",),
            skip_files=(rule,),
        )
    )

    differing = []
    for path, expected in SPELLED.items():
        for _ in range(SPELLINGS):
            spelling = respelled(path, picks)
            absolute = str(tmp_path / spelling)
            disk = (
                on_disk.admits(spelling, is_file=True),
                on_disk.admits(absolute, is_file=True),
            )
            hub_answer = on_hub.admits(f"{repository}/{spelling}", is_file=True)
            if set(disk) | {hub_answer} != {expected}:
                differing.append((spelling, disk, hub_answer))

    assert differing == []
    assert TreeOnlyClient.asked == []


def test_a_stored_location_the_grammar_refuses_is_said_by_position_at_declaration(
    tmp_path: Path,
) -> None:
    """A stored hub location the grammar cannot read once reached the survey's line as the whole dataset URI with its revision, repeated in the parser's words, at the revision check.

    The declaration refuses it first, by the location's position and the kind alone.
    """

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    source = replace(
        source_over(tmp_path / "unused"),
        entries=(
            FileEntry(path=f"{repository}/train/row.json"),
            FileEntry(path="hf://datasets/example-org"),
        ),
    )

    with pytest.raises(ValueError) as refused:
        declaration_of(source)

    assert str(refused.value) == "location 2 of 2: not a hub location"


@pytest.mark.parametrize(
    ("part", "said"),
    [
        ({"subsets": ("test/../train",)}, "subset 1 of 1: a parent segment"),
        ({"subsets": ("tr\0ain",)}, "subset 1 of 1: a NUL byte"),
        ({"skip_files": ("*/../",)}, "skip rule 1 of 1: a parent segment"),
        ({"skip_files": ("tr\0ain/files/",)}, "skip rule 1 of 1: a NUL byte"),
        ({"skip_files": ("*.js\0on",)}, "skip rule 1 of 1: a NUL byte"),
    ],
    ids=[
        "a subset with a parent segment",
        "a subset with a NUL",
        "a component rule with a parent segment",
        "a prefix rule with a NUL",
        "a suffix rule with a NUL",
    ],
)
def test_a_subset_or_a_rule_with_a_parent_segment_or_a_nul_is_refused_at_declaration(
    tmp_path: Path, part: dict[str, tuple[str, ...]], said: str
) -> None:
    """A subset `test/../train` once folded to `train` and admitted its rows, and a NUL in a prefix rule or a `..` in a component rule passed declaration: every spelling goes through the one form's refusals first, said by its position and the kind."""

    source = declared(source_over(tmp_path), **part)

    with pytest.raises(ValueError) as refused:
        declaration_of(source)

    assert str(refused.value) == said


# The two spellings every path, rule and subset refuses, each by its kind.
REFUSED_SPELLINGS = {"..": "a parent segment", "\0": "a NUL byte"}


def unspelled(path: str, mark: str, picks: random.Random) -> str:
    """The path with a parent segment or a NUL byte put in at a place the picks choose: a `..` as a segment of its own, a NUL inside one part."""

    parts = path.split("/")
    at = picks.randrange(len(parts))
    if mark == "..":
        parts.insert(at, mark)
    else:
        parts[at] = parts[at][:1] + mark + parts[at][1:]

    return "/".join(parts)


def test_every_spelling_with_a_parent_segment_or_a_nul_is_refused_by_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusals of the one form once held for locations alone.

    For a seeded pick of places in each path, a parent segment or a NUL byte is refused by its
    kind as a location, on disk and on the hub, and as a prefix rule, a component rule or a subset
    at declaration, by position.
    """

    picks = random.Random(SPELLING_SEED)
    monkeypatch.chdir(tmp_path)
    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    TreeOnlyClient.listing = {}
    TreeOnlyClient.asked = []
    monkeypatch.setattr(hub, "hub_client", TreeOnlyClient)
    boundary = Boundary.of(
        declared(source_over(tmp_path / "unused"), subsets=("train",))
    )

    differing = []
    for path in SPELLED:
        for _ in range(SPELLINGS):
            mark, kind = picks.choice(list(REFUSED_SPELLINGS.items()))
            spelling = unspelled(respelled(path, picks), mark, picks)
            for location in (spelling, f"{repository}/{spelling}"):
                with pytest.raises(ValueError) as refused:
                    boundary.admits(location, is_file=True)
                if str(refused.value) != kind:
                    differing.append((location, str(refused.value)))
            marked = next(part for part in spelling.split("/") if mark in part)
            for part, position in (
                ({"skip_files": (f"{spelling}/",)}, "skip rule 1 of 1"),
                ({"skip_files": (f"*/{marked}/",)}, "skip rule 1 of 1"),
                ({"subsets": (spelling,)}, "subset 1 of 1"),
            ):
                with pytest.raises(ValueError) as refused:
                    declaration_of(declared(source_over(tmp_path / "unused"), **part))
                if str(refused.value) != f"{position}: {kind}":
                    differing.append((part, str(refused.value)))

    assert differing == []
    assert TreeOnlyClient.asked == []


@pytest.mark.parametrize("spelling", ["train", "train/", "./train/"])
def test_a_declared_model_s_subset_is_read_in_the_one_canonical_form(
    tmp_path: Path, spelling: str
) -> None:
    """Admission once folded a subset's spelling while the declared-model lookup read the mapping by its typed keys, so `train/` admitted its rows and gave them no model, the missing-model problem following in a complete survey.

    The Declaration holds one canonical map, and admission and the lookup both read it.
    """

    train, _, _ = split_files(tmp_path)
    source = declared(
        source_over(tmp_path),
        subsets=(spelling,),
        skip_files=("*/files/",),
        declared_model={spelling: "example-model-t"},
    )

    boundary = Boundary.of(source)
    assert boundary.admits(train, is_file=True) is True
    assert boundary.declared_model_for(train) == "example-model-t"

    recorded, models = surveyed(source, tmp_path)

    assert (recorded.subsets, models) == ([spelling], {"t1": "example-model-t"})


@pytest.mark.parametrize(
    ("keys", "position"),
    [(("data/", "train/"), 1), (("train/", "data/"), 2), (("test/", "train/"), 1)],
    ids=["a stray key first", "a stray key second", "a disjoint stray key"],
)
def test_a_declared_model_key_outside_the_declared_subsets_is_refused_by_position(
    tmp_path: Path, keys: tuple[str, str], position: int
) -> None:
    """The lookup once scanned every declared-model key in insertion order while admission read the declared subsets, so a key for a subset not selected could override the selected one by its place.

    When subsets are declared, every key is one of them, or the declaration refuses it by position.
    """

    source = declared(
        source_over(tmp_path),
        subsets=("train/",),
        declared_model={key: f"example-{key.rstrip('/')}" for key in keys},
    )

    with pytest.raises(ValueError) as refused:
        declaration_of(source)

    assert (
        str(refused.value) == f"declared model {position} of 2: not a declared subset"
    )


def test_over_the_whole_set_the_longest_declared_model_key_names_the_row(
    tmp_path: Path,
) -> None:
    """With no subsets declared, the lookup once took the first key naming the row, so a key nested under another never won: the longest canonical key naming the row's path names its model, and each row gets its own."""

    train, test, big = split_files(tmp_path)
    nested = declared(
        source_over(tmp_path),
        declared_model={"train": "example-train", "train/files": "example-files"},
    )
    boundary = Boundary.of(nested)
    assert boundary.declared_model_for(train) == "example-train"
    assert boundary.declared_model_for(big) == "example-files"
    assert boundary.declared_model_for(test) is None

    disjoint = declared(
        source_over(tmp_path),
        skip_files=("*/files/",),
        declared_model={"train": "example-train", "test": "example-test"},
    )

    recorded, models = surveyed(disjoint, tmp_path)

    assert (recorded.subsets, models) == (
        [],
        {"t1": "example-train", "u1": "example-test"},
    )


def test_two_declared_model_keys_of_one_length_naming_a_row_are_refused(
    tmp_path: Path,
) -> None:
    """With no subsets declared, two keys of one length that both name a row's path leave its model to their order, so the lookup refuses the row by position instead of choosing."""

    source = declared(
        source_over(tmp_path),
        declared_model={"abcd": "example-a", "wxyz": "example-b"},
    )

    with pytest.raises(ValueError) as refused:
        Boundary.of(source).declared_model_for(
            str(tmp_path / "abcd" / "wxyz" / "row.jsonl")
        )

    assert str(refused.value) == "two declared subsets of one length name the row"


# A name no refusal, printed line or traceback may carry: planted as the name of an entry typed as the other kind, and as the path of a tampered ticket.
PLANTED_NAME = "planted-secret-name"


class MismatchClient(TreeOnlyClient):
    """The stand-in hub whose tree lists a folder under the planted name and answers 404 to every read of bytes: what a file entry the hub holds as a folder meets at its open."""

    def stream(self, method: str, url: str, headers: dict[str, str]) -> object:
        if "/tree/" in url:
            return super().stream(method, url, headers)

        type(self).asked.append(url)
        request = httpx2.Request("GET", url)
        response = httpx2.Response(404, request=request)
        raise httpx2.HTTPStatusError("missing", request=request, response=response)


def nothing_planted(error: BaseException, printed: str) -> None:
    """The planted name is in no line of the refusal, its traceback, its causes or the printed lines."""

    lines = "".join(traceback.format_exception(error)) + str(error) + printed

    assert PLANTED_NAME not in lines


def test_a_file_entry_the_hub_holds_as_a_folder_is_refused_at_open_by_position_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An entry stated as a file is opened, never listed: when the hub holds a folder under its path, the open is the hub's 404, said by the entry's position and the status, the planted folder name in no line though the request carried it."""

    repository = f"hf://datasets/example-org/example-set@{HUB_COMMIT}"
    MismatchClient.listing = {"": [entry(PLANTED_NAME, "directory")]}
    MismatchClient.asked = []
    monkeypatch.setattr(hub, "hub_client", MismatchClient)
    source = replace(
        source_over(tmp_path / "unused"),
        entries=(FileEntry(path=f"{repository}/{PLANTED_NAME}"),),
        reader=json_files.DOCUMENTS,
    )

    with pytest.raises(FileNotFoundError) as refused:
        survey(
            Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
        )

    assert str(refused.value) == "location 1 of 1: HTTP 404"
    assert PLANTED_NAME in source.entries[0].path
    assert any(PLANTED_NAME in url for url in MismatchClient.asked)
    nothing_planted(refused.value, capsys.readouterr().err)


def test_a_folder_entry_that_is_a_file_is_refused_at_listing_by_position_and_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An entry stated as a folder is listed, never opened: when the disk holds a file under its path, the listing is the system's refusal, said by the entry's position and the kind, the planted file name in no line."""

    file = tmp_path / PLANTED_NAME
    file.write_text(json.dumps({"id": "t1", "kind": "a", "model": None}) + "\n")
    source = replace(source_over(tmp_path), entries=(FolderEntry(path=str(file)),))

    with pytest.raises(FileNotFoundError) as refused:
        survey(
            Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
        )

    assert str(refused.value) == "location 1 of 1: missing"
    assert PLANTED_NAME in source.entries[0].path
    nothing_planted(refused.value, capsys.readouterr().err)


def test_a_door_refuses_a_declared_entry_asked_for_as_the_other_kind_by_position(
    tmp_path: Path,
) -> None:
    """A reader that opens a declared folder, or lists a declared file, is refused by the door before any request, by the entry's position and the kind: the stated kind binds the read, not the reader's guess."""

    folder = written_folder(tmp_path, with_skipped=False)
    as_file = replace(source_over(folder), reader=parquet.READER)
    as_folder = replace(
        source_over(folder),
        entries=(FileEntry(path=str(folder / "extra" / "kept.jsonl")),),
    )

    with pytest.raises(OSError, match=f"^location 1 of 1: {FOLDER_OPENED}$"):
        planned(as_file, 0)
    with pytest.raises(OSError, match=f"^location 1 of 1: {FILE_LISTED}$"):
        planned(as_folder, 0)


def test_a_tampered_ticket_is_refused_by_the_worker_s_own_boundary_by_position(
    tmp_path: Path,
) -> None:
    """A worker re-admits its ticket against a boundary it builds from the source itself.

    A ticket naming a path outside the folder, a path a rule skips, an entry position the
    declaration lacks or another repository reads nothing, refused by the entry's position and
    the kind, the planted path in no line; the plan's own ticket reads its rows.
    """

    folder = written_folder(tmp_path)
    outside = tmp_path / "outside" / PLANTED_NAME
    outside.parent.mkdir()
    outside.write_text(json.dumps({"id": "x1", "kind": "a", "model": None}) + "\n")
    source = declared(source_over(folder), skip_files=SKIP_RULES)
    options = Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
    works, _ = works_of(options, ())
    work = works[0]
    tampered = {
        "a path outside the folder": replace(work.ticket, path=str(outside)),
        "a path a prefix rule skips": replace(
            work.ticket, path=str(folder / "data" / "files" / "big.jsonl")
        ),
        "a path a component rule skips": replace(
            work.ticket, path=str(folder / "extra" / "skipped" / "part.jsonl")
        ),
        "a path a suffix rule skips": replace(
            work.ticket, path=str(folder / "extra" / "notes.workspace.jsonl")
        ),
        "an entry position of zero": replace(work.ticket, entry=0),
        "an entry position past the declaration": replace(work.ticket, entry=2),
        "the companion repository": replace(work.ticket, repository="companion"),
        "a negative count": replace(work.ticket, rows=-1),
    }

    refusals = {}
    for case, ticket in tampered.items():
        with pytest.raises(OutsideDeclaredError) as refused:
            read_group(replace(work, ticket=ticket))
        refusals[case] = str(refused.value)
        nothing_planted(refused.value, "")

    assert refusals == {
        case: f"location {ticket.entry} of 1: {OUTSIDE_DECLARED}"
        for case, ticket in tampered.items()
    }
    assert len(read_group(work).summaries) == work.ticket.rows


def test_a_tampered_ticket_naming_a_file_outside_the_subset_under_a_folder_entry_is_refused(
    tmp_path: Path,
) -> None:
    """Under a folder entry a group is a file or a folder as the plan's boundary admitted it, and the worker re-admits it as that kind.

    A ticket moved to a file the subset leaves out, under the same folder, reads nothing,
    refused by the entry's position and the kind, while the plan's own ticket reads its rows.
    """

    folder = written_folder(tmp_path)
    source = declared(source_over(folder), subsets=("train",), skip_files=SKIP_RULES)
    options = Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
    works, _ = works_of(options, ())
    work = works[0]
    outside_subset = replace(
        work.ticket, path=str(folder / "data" / "test-00000-of-00001.jsonl")
    )

    with pytest.raises(OutsideDeclaredError) as refused:
        read_group(replace(work, ticket=outside_subset))

    assert str(refused.value) == f"location 1 of 1: {OUTSIDE_DECLARED}"
    assert len(read_group(work).summaries) == work.ticket.rows

    one_file = replace(
        source_over(folder),
        entries=(FileEntry(path=str(folder / "extra" / "kept.jsonl")),),
        reader=JSONL_READER,
    )
    (file_work,) = works_of(replace(options, source=one_file), ())[0]

    assert file_work.ticket.regular is True
    with pytest.raises(OutsideDeclaredError):
        read_group(replace(file_work, ticket=replace(file_work.ticket, regular=False)))


def test_a_regular_file_named_like_a_skip_component_is_read_under_its_folder_entry(
    tmp_path: Path,
) -> None:
    """A component rule names folders, never a file whose own name is the component.

    A regular file named `files` under a folder entry whose rules hold `*/files/` is listed as
    a file, re-admitted by the worker as a file, and read, while the folder of that name, and
    every file under it, stays out.
    """

    folder = written_folder(tmp_path)
    (folder / "extra" / "files").write_text(
        json.dumps({"id": "f1", "kind": "a", "model": None}) + "\n", encoding="utf-8"
    )
    source = declared(source_over(folder), skip_files=("*/files/", *SKIP_RULES[1:]))
    options = Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
    works, _ = works_of(options, ())
    named_like_component = [
        work for work in works if work.ticket.path.endswith("/extra/files")
    ]

    assert [work.ticket.regular for work in named_like_component] == [True]
    assert [
        row.source_id
        for row in [
            summary
            for work in named_like_component
            for summary in read_group(work).summaries
        ]
    ] == ["f1"]
    assert not any("/data/files/" in work.ticket.path for work in works)


def test_a_companion_entry_plans_no_unit_and_opens_no_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A companion entry is the companion doors' to read, never a reader's: a plan over a source whose one entry is a companion file lists nothing, and a local file staged at that relative path under the current folder is never opened."""

    companion = Companion(
        opener=OpenerFromRepository(
            host="disk",
            repository=str(tmp_path / "companion"),
            revisions=[{"since": None, "commit": "0" * 40}],
            prep=FilePrep(
                kind="file",
                path="problems/{task}/instruction.md",
                strip_leading_comment=False,
                replaced=None,
                id_form=None,
            ),
        ),
    )
    local = tmp_path / "problems" / "alpha" / "instruction.md"
    local.parent.mkdir(parents=True)
    local.write_text(json.dumps({"id": "x1", "kind": "a", "model": None}) + "\n")
    monkeypatch.chdir(tmp_path)
    opened: list[str] = []
    original = hub.opened

    def recording(location: str) -> object:
        opened.append(location)
        return original(location)

    monkeypatch.setattr(hub, "opened", recording)
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(
                FileEntry(path="problems/alpha/instruction.md", repository="companion"),
            ),
            reader=JSONL_READER,
        ),
        companion=companion,
    )

    plan = planned(source, 0)

    assert (plan.units, opened) == ([], [])


def test_a_companion_ticket_is_refused_at_the_primary_reader_by_position_and_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker re-admits its ticket for the primary reader, so a companion ticket, though the boundary admits it, reaches no reader.

    A companion's files have no reader yet, and the primary one would open the
    companion-relative path under the current folder.

    A companion ticket handed to read_group is refused by the entry's position and the kind, the
    file staged at that relative path under the current folder never opened; the primary
    ticket of the same source is admitted for the primary reader.
    """

    companion = Companion(
        opener=OpenerFromRepository(
            host="disk",
            repository=str(tmp_path / "companion"),
            revisions=[{"since": None, "commit": "0" * 40}],
            prep=FilePrep(
                kind="file",
                path="problems/{task}/instruction.md",
                strip_leading_comment=False,
                replaced=None,
                id_form=None,
            ),
        ),
    )
    staged = tmp_path / "problems" / "alpha" / "instruction.md"
    staged.parent.mkdir(parents=True)
    staged.write_text(json.dumps({"id": "x1", "kind": "a", "model": None}) + "\n")
    monkeypatch.chdir(tmp_path)
    opened: list[str] = []
    original = hub.opened

    def recording(location: str) -> object:
        opened.append(location)
        return original(location)

    monkeypatch.setattr(hub, "opened", recording)
    folder = written_folder(tmp_path, with_skipped=False)
    source = declared(
        replace(
            source_over(folder),
            entries=(
                FileEntry(path=str(folder / "extra" / "kept.jsonl")),
                FileEntry(path="problems/alpha/instruction.md", repository="companion"),
            ),
            reader=JSONL_READER,
        ),
        companion=companion,
    )
    options = Options(code=CODE, source=source, out=tmp_path / "out", tokenizer="words")
    (work,) = works_of(options, ())[0]
    boundary = Boundary.of(source)
    boundary.admits_entry(source.entries[1])
    companion_ticket = boundary.ticket_of(
        2, RowGroup("problems/alpha/instruction.md", 0, 1, 10)
    )

    with pytest.raises(OutsideDeclaredError) as refused:
        read_group(replace(work, ticket=companion_ticket))

    assert str(refused.value) == f"location 2 of 2: {ANOTHER_REPOSITORY}"
    assert opened == []
    assert Boundary.of(source).admitted(work.ticket, "primary") == RowGroup(
        str(folder / "extra" / "kept.jsonl"), 0, 1, work.ticket.bytes
    )


def test_a_companion_entry_s_ticket_keeps_its_own_path_and_re_admits(
    tmp_path: Path,
) -> None:
    """A companion entry's path is its one spelling under the companion's root, never a path on this host: its ticket carries that spelling, no resolved host path, and the worker's boundary re-admits it by the companion's forms."""

    companion = Companion(
        opener=OpenerFromRepository(
            host="disk",
            repository=str(tmp_path / "companion"),
            revisions=[{"since": None, "commit": "0" * 40}],
            prep=FilePrep(
                kind="file",
                path="problems/{task}/instruction.md",
                strip_leading_comment=False,
                replaced=None,
                id_form=None,
            ),
        ),
    )
    source = declared(
        replace(
            source_over(tmp_path / "unused"),
            entries=(
                FileEntry(path="problems/alpha/instruction.md", repository="companion"),
            ),
        ),
        companion=companion,
    )
    boundary = Boundary.of(source)

    assert boundary.admits_entry(source.entries[0]) is True
    ticket = boundary.ticket_of(1, RowGroup("problems/alpha/instruction.md", 0, 1, 10))

    assert (ticket.repository, ticket.path) == (
        "companion",
        "problems/alpha/instruction.md",
    )
    assert str(tmp_path) not in ticket.path
    assert Boundary.of(source).admitted(ticket, "companion") == RowGroup(
        "problems/alpha/instruction.md", 0, 1, 10
    )
    with pytest.raises(OutsideDeclaredError):
        Boundary.of(source).admitted(
            replace(ticket, path="notes/README.md"), "companion"
        )
    with pytest.raises(OutsideDeclaredError):
        Boundary.of(source).admitted(
            replace(ticket, path=f"{ticket.path}/example"), "companion"
        )
    with pytest.raises(OutsideDeclaredError):
        Boundary.of(source).admitted(replace(ticket, regular=False), "companion")
    with pytest.raises(OutsideDeclaredError, match=f": {ANOTHER_REPOSITORY}$"):
        Boundary.of(source).admitted(ticket, "primary")
    with pytest.raises(OutsideDeclaredError, match=r"never admitted$"):
        Boundary.of(source).ticket_of(
            1, RowGroup("problems/beta/instruction.md", 0, 1, 1)
        )


def test_a_fourth_kind_a_third_repository_or_a_kind_against_its_spelling_is_refused_at_the_contract() -> (
    None
):
    """The entry kinds and the repositories are closed sums on the contract: a kind outside them is refused by the union's adapter, a repository or a spelling outside them by the entry's own contract, by place and kind, the path in no line.

    A companion entry is a file, the one kind a companion's forms name, so a folder or a glob
    in the companion repository is refused at the contract too.

    A file or a folder named with a pattern character, and a glob without one in its last
    component, are refused by the entry's own rule, so a kind never disagrees with its spelling.
    """

    adapter: TypeAdapter[SourceEntry] = TypeAdapter(SourceEntry)

    assert adapter.validate_python({"kind": "glob", "path": "a/*.json"}) == GlobEntry(
        path="a/*.json"
    )
    assert FileEntry(path="a/b.json").repository == "primary"
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "link", "path": "a/b"})

    refusals = []
    for build in (
        lambda: FileEntry(path="a/b.json", repository="judge"),
        lambda: FolderEntry(path="a/b", repository="companion"),
        lambda: GlobEntry(path="a/*.md", repository="companion"),
        lambda: FileEntry(path="a/*.json"),
        lambda: FolderEntry(path="a/b?"),
        lambda: GlobEntry(path="a*/b.json"),
        lambda: GlobEntry(path="a/b.json"),
    ):
        with pytest.raises(RefusalError) as refused:
            build()
        refusals.append(str(refused.value))

    assert refusals == [
        "repository: Input should be 'primary' or 'companion'",
        "repository: Input should be 'primary'",
        "repository: Input should be 'primary'",
        f"path: {EntryReason.PATTERN_IN_A_NAME}",
        f"path: {EntryReason.PATTERN_IN_A_NAME}",
        f"path: {EntryReason.PATTERN_ABOVE_THE_NAME}",
        f"path: {EntryReason.NO_PATTERN}",
    ]
    assert all("a/" not in line for line in refusals)


def test_a_path_declared_twice_or_a_stray_companion_entry_is_refused_at_declaration(
    tmp_path: Path,
) -> None:
    """One kind per path and a companion entry only beside a declared companion: the declaration refuses both by the entry's position and the kind, so a door's kind table and the companion gate are total by construction."""

    folder = written_folder(tmp_path, with_skipped=False)
    twice = replace(
        source_over(folder),
        entries=(FolderEntry(path=str(folder)), FileEntry(path=f"{folder}/")),
    )
    stray = replace(
        source_over(folder),
        entries=(
            FileEntry(path="problems/alpha/instruction.md", repository="companion"),
        ),
    )
    companion_twice = replace(
        source_over(folder),
        entries=(
            FileEntry(path="problems/alpha/instruction.md", repository="companion"),
            FileEntry(path="problems/alpha/instruction.md", repository="companion"),
        ),
        companion=Companion(
            opener=OpenerFromRepository(
                host="disk",
                repository=str(tmp_path / "companion"),
                revisions=[{"since": None, "commit": "0" * 40}],
                prep=FilePrep(
                    kind="file",
                    path="problems/{task}/instruction.md",
                    strip_leading_comment=False,
                    replaced=None,
                    id_form=None,
                ),
            ),
        ),
    )

    with pytest.raises(ValueError, match=r"^location 2 of 2: a path declared already$"):
        declaration_of(twice)
    with pytest.raises(ValueError, match=r"^location 2 of 2: a path declared already$"):
        declaration_of(companion_twice)
    with pytest.raises(
        ValueError,
        match=r"^location 1 of 1: a companion entry on a source without a companion$",
    ):
        declaration_of(stray)

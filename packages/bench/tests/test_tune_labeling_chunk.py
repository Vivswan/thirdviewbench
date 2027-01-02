"""Tests of chunk.py over a hand-written batch and template: example sessions and uuids, no real id, no session text."""

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from thirdviewbench.data.tune.labeling.chunk import main

# Two example sessions; the uuids are numbered from 1.
SESSIONS = (
    "22222222-2222-4222-8222-222222222222",
    "33333333-3333-4333-8333-333333333333",
)

# The template, every placeholder once.
TEMPLATE = "Family {family}\nRead {batch_file}\nWrite {output_file}\n"

# The name rule as every refusal quotes it.
NAME_RULE = (
    "ASCII letters, digits and underscores, no digit first, at most 32 characters"
)


def uuid_of(number: int) -> str:
    """The example uuid of unit `number`."""

    return f"00000000-0000-4000-8000-{number:012d}"


def sha256_of(path: Path) -> str:
    """The sha256 of the file at `path`."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_line(session: str, number: int) -> str:
    """One unlabeled unit of the batch, as its line."""

    return json.dumps(
        {"session": session, "uuid": uuid_of(number), "label": "", "leaves": []}
    )


def write_inputs(folder: Path) -> list[str]:
    """A three-row batch over the two sessions, the template, and the record pinning the template's sha256, as the arguments naming them with --out under `folder` and a cap of 2."""

    batch = folder / "units.jsonl"
    batch.write_text(
        unit_line(SESSIONS[0], 1)
        + "\n"
        + unit_line(SESSIONS[0], 2)
        + "\n"
        + unit_line(SESSIONS[1], 3)
        + "\n",
        encoding="utf-8",
    )
    template = folder / "labeler-brief.md"
    template.write_text(TEMPLATE, encoding="utf-8")
    record = folder / "record.json"
    record.write_text(
        json.dumps({"briefs": {template.name: {"sha256": sha256_of(template)}}}),
        encoding="utf-8",
    )

    return [
        "--batch",
        str(batch),
        "--out",
        str(folder / "out"),
        "--template",
        str(template),
        "--record",
        str(record),
        "--cap",
        "2",
    ]


def refusal(argv: list[str]) -> str:
    """The one-line refusal main exits with under `argv`."""

    with pytest.raises(SystemExit) as caught:
        main(argv)

    return str(caught.value)


def test_chunk_writes_one_brief_per_given_family_per_chunk_and_the_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three given names make three briefs per chunk, each named by its family and filled with it, the chunk's path and the output's path, with no panel baked in; chunks.json pins every chunk's rows, sessions and sha256."""

    arguments = write_inputs(tmp_path)
    out = tmp_path / "out"

    main([*arguments, "--families", "red", "green", "blue"])

    assert sorted(path.relative_to(out).as_posix() for path in out.rglob("*")) == [
        "briefs",
        "briefs/blue-chunk-01.md",
        "briefs/blue-chunk-02.md",
        "briefs/green-chunk-01.md",
        "briefs/green-chunk-02.md",
        "briefs/red-chunk-01.md",
        "briefs/red-chunk-02.md",
        "chunk-01.jsonl",
        "chunk-02.jsonl",
        "chunks.json",
        "families",
    ]
    assert (out / "chunk-01.jsonl").read_text() == (
        unit_line(SESSIONS[0], 1) + "\n" + unit_line(SESSIONS[0], 2) + "\n"
    )
    assert (out / "chunk-02.jsonl").read_text() == unit_line(SESSIONS[1], 3) + "\n"
    assert (out / "briefs" / "blue-chunk-02.md").read_text() == (
        f"Family blue\nRead {out / 'chunk-02.jsonl'}\nWrite {out / 'families' / 'blue-chunk-02.jsonl'}\n"
    )
    assert json.loads((out / "chunks.json").read_text()) == {
        "batch": str(tmp_path / "units.jsonl"),
        "batch_sha256": sha256_of(tmp_path / "units.jsonl"),
        "template_sha256": sha256_of(tmp_path / "labeler-brief.md"),
        "cap": 2,
        "chunks": [
            {
                "chunk": "chunk-01",
                "rows": 2,
                "sessions": 1,
                "sha256": sha256_of(out / "chunk-01.jsonl"),
            },
            {
                "chunk": "chunk-02",
                "rows": 1,
                "sessions": 1,
                "sha256": sha256_of(out / "chunk-02.jsonl"),
            },
        ],
    }
    assert capsys.readouterr().out == (
        "units.jsonl: 3 rows in 2 chunks of at most 2, briefs for red, green, blue\n"
    )


@pytest.mark.parametrize(
    ("case", "names", "message"),
    [
        ("one name", ["red"], "--families: 1 given, a panel is 2 or more families"),
        (
            "four names",
            ["red", "green", "blue", "amber"],
            "--families: 4 given, a panel is odd (an even panel could tie, and a tie could only be settled positive)",
        ),
        (
            "a name outside ASCII",
            ["red", "r\u00e9d", "blue"],
            f"--families: name 2 is no family name: {NAME_RULE}",
        ),
        (
            "an even count",
            ["red", "blue"],
            "--families: 2 given, a panel is odd (an even panel could tie, and a tie could only be settled positive)",
        ),
        (
            "a name twice",
            ["red", "blue", "red"],
            "--families: the family red is given twice",
        ),
        (
            "a hyphen in a name",
            ["red", "sky-blue"],
            f"--families: name 2 is no family name: {NAME_RULE}",
        ),
        (
            "a digit first",
            ["2nd", "blue"],
            f"--families: name 1 is no family name: {NAME_RULE}",
        ),
        (
            "a name over the cap",
            ["red", "b" * 33],
            f"--families: name 2 is no family name: {NAME_RULE}",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and " " in value else None,
)
def test_chunk_refuses_a_panel_off_the_rule_by_place_before_writing(
    tmp_path: Path, case: str, names: list[str], message: str
) -> None:
    """One name, an even count of two or four, a name twice, or a name outside the rule, a non-ASCII one included, is refused naming the flag and the place or the count, a name's text only once it passed the rule, and nothing is written."""

    arguments = write_inputs(tmp_path)

    assert refusal([*arguments, "--families", *names]) == f"chunk: {message}", case
    assert not (tmp_path / "out").exists()


def test_chunk_refuses_an_edited_template_by_its_pinned_sha256(tmp_path: Path) -> None:
    """A template whose sha256 is not the one its record pins is refused as one line naming the template by its name alone, never its folder, so a labeler never reads an edited brief."""

    arguments = write_inputs(tmp_path)
    template = tmp_path / "labeler-brief.md"
    template.write_text(TEMPLATE + "An added line\n", encoding="utf-8")

    pinned = json.loads((tmp_path / "record.json").read_text())["briefs"][template.name]

    refused = refusal([*arguments, "--families", "red", "green", "blue"])

    assert refused == (
        "chunk: labeler-brief.md: is not the brief the record pins, by sha256"
    )
    assert sha256_of(template)[:8] not in refused
    assert pinned["sha256"][:8] not in refused
    assert str(tmp_path) not in refused
    assert not (tmp_path / "out").exists()


def test_chunk_names_a_symlinked_template_as_given_never_by_its_target(
    tmp_path: Path,
) -> None:
    """A --template given through a symlink is refused under the name given, never the target's: the pin lookup follows the link, since the record pins a brief under the name it resolves to, and both refusals name the argument's own basename.

    Unpinned first (the record pins labeler-brief.md alone), then pinned under the resolved name
    with another sha256, then pinned right but not UTF-8; the planted target name is absent from
    every line.
    """

    arguments = write_inputs(tmp_path)
    hidden = tmp_path / "hidden-brief.md"
    (tmp_path / "labeler-brief.md").rename(hidden)
    alias = tmp_path / "alias.md"
    alias.symlink_to(hidden)
    arguments[arguments.index("--template") + 1] = str(alias)
    families = ["--families", "red", "green", "blue"]

    unpinned = refusal([*arguments, *families])
    assert unpinned == "chunk: record.json: pins no brief named alias.md"

    (tmp_path / "record.json").write_text(
        json.dumps({"briefs": {hidden.name: {"sha256": "0" * 64}}}), encoding="utf-8"
    )
    mismatched = refusal([*arguments, *families])
    assert mismatched == "chunk: alias.md: is not the brief the record pins, by sha256"

    hidden.write_bytes(b"\xff\n")
    (tmp_path / "record.json").write_text(
        json.dumps({"briefs": {hidden.name: {"sha256": sha256_of(hidden)}}}),
        encoding="utf-8",
    )
    undecodable = refusal([*arguments, *families])
    assert undecodable == "chunk: alias.md: not UTF-8: invalid start byte at byte 0"
    assert "hidden-brief" not in unpinned + mismatched + undecodable
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["--batch", "--template", "--record"])
def test_chunk_refuses_a_missing_input_by_its_name_exiting_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    """A missing batch, template or record is refused by argparse, exit 2, naming the file by its name alone, never its folder; nothing is written."""

    arguments = write_inputs(tmp_path)
    arguments[arguments.index(flag) + 1] = str(tmp_path / "deep" / "missing.file")

    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--families", "red", "green", "blue"])

    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert f"argument {flag}: missing.file: no such file" in error
    assert str(tmp_path) not in error
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("case", "name", "content", "message"),
    [
        (
            "a batch holding a brace",
            "units.jsonl",
            b"{\n",
            "units.jsonl:1: not JSON at character 1",
        ),
        (
            "a batch with a byte outside UTF-8",
            "units.jsonl",
            b"\xff\n",
            "units.jsonl: not UTF-8: invalid start byte at byte 0",
        ),
        (
            "a batch row that is an empty object",
            "units.jsonl",
            b"{}\n",
            "units.jsonl:1: session: Field required",
        ),
        (
            "a template with a byte outside UTF-8",
            "labeler-brief.md",
            b"\xff\n",
            "labeler-brief.md: not UTF-8: invalid start byte at byte 0",
        ),
        (
            "a record holding a brace",
            "record.json",
            b"{\n",
            "record.json: not JSON at character 2",
        ),
        (
            "a record with a byte outside UTF-8",
            "record.json",
            b"\xff\n",
            "record.json: not UTF-8: invalid start byte at byte 0",
        ),
        (
            "a record that is an empty object",
            "record.json",
            b"{}\n",
            "record.json: briefs: Field required",
        ),
        (
            "a record pinning no brief",
            "record.json",
            b'{"briefs": {}}\n',
            "record.json: pins no brief named labeler-brief.md",
        ),
        (
            "a batch id of 4301 digits",
            "units.jsonl",
            b'{"session": '
            + b"1" * 4301
            + b', "uuid": "x", "label": "", "leaves": []}\n',
            "units.jsonl:1: an integer past 4300 digits",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and " " in value else None,
)
def test_chunk_refuses_a_malformed_input_as_one_line_before_writing(
    tmp_path: Path, case: str, name: str, content: bytes, message: str
) -> None:
    """A batch, template or record that is not UTF-8, not JSON, off its shape, pinning no brief, or holding an id past the parser's integer limit is refused as one line by the file's name, the line and the kind, nothing written under --out."""

    arguments = write_inputs(tmp_path)
    (tmp_path / name).write_bytes(content)
    if name == "labeler-brief.md":
        pins = {"briefs": {name: {"sha256": sha256_of(tmp_path / name)}}}
        (tmp_path / "record.json").write_text(json.dumps(pins), encoding="utf-8")

    refused = refusal([*arguments, "--families", "red", "green", "blue"])

    assert refused == f"chunk: {message}", case
    assert str(tmp_path) not in refused
    assert not (tmp_path / "out").exists()


def snapshot(out: Path) -> dict[str, Any]:
    """What chunk wrote under `out`, by bytes: each chunk file's and brief's sha256 by relative path, and chunks.json's chunks list."""

    files = [
        path for path in out.rglob("*") if path.is_file() and path.name != "chunks.json"
    ]
    written: dict[str, Any] = {
        path.relative_to(out).as_posix(): sha256_of(path) for path in files
    }
    written["chunks"] = json.loads((out / "chunks.json").read_text())["chunks"]

    return written


def test_a_crlf_batch_and_template_write_the_bytes_their_lf_twins_write(
    tmp_path: Path,
) -> None:
    """A batch and a template with CRLF line ends give the chunk files, the briefs and the chunk entries their LF twins give, since the kit reads text as Python's text mode decodes it; only the inputs' own sha256, of their bytes, differ."""

    out = tmp_path / "out"
    runs = {}
    for ending in ("lf", "crlf"):
        folder = tmp_path / ending
        folder.mkdir()
        arguments = write_inputs(folder)
        arguments[arguments.index("--out") + 1] = str(out)
        if ending == "crlf":
            for name in ("units.jsonl", "labeler-brief.md"):
                path = folder / name
                path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            pins = {
                "briefs": {
                    "labeler-brief.md": {
                        "sha256": sha256_of(folder / "labeler-brief.md")
                    }
                }
            }
            (folder / "record.json").write_text(json.dumps(pins), encoding="utf-8")
        shutil.rmtree(out, ignore_errors=True)
        main([*arguments, "--families", "red", "green", "blue"])
        runs[ending] = (snapshot(out), json.loads((out / "chunks.json").read_text()))

    assert runs["crlf"][0] == runs["lf"][0]
    assert runs["crlf"][1]["batch_sha256"] != runs["lf"][1]["batch_sha256"]
    assert runs["crlf"][1]["template_sha256"] != runs["lf"][1]["template_sha256"]


def test_a_template_given_through_a_symlink_is_pinned_under_the_name_it_resolves_to(
    tmp_path: Path,
) -> None:
    """A template given as a symlink is looked up in the record by the name of the file it resolves to, and chunks.json pins that file's sha256."""

    arguments = write_inputs(tmp_path)
    alias = tmp_path / "alias.md"
    alias.symlink_to(tmp_path / "labeler-brief.md")
    arguments[arguments.index("--template") + 1] = str(alias)

    main([*arguments, "--families", "red", "green", "blue"])

    pins = json.loads((tmp_path / "out" / "chunks.json").read_text())
    assert pins["template_sha256"] == sha256_of(tmp_path / "labeler-brief.md")
    assert (tmp_path / "out" / "briefs" / "red-chunk-01.md").exists()


def test_each_input_is_read_once_and_never_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch, the template and the record are each read once, as bytes, so the hashes chunk records are of the bytes it read; Path.read_text is never called."""

    arguments = write_inputs(tmp_path)
    reads: Counter[str] = Counter()
    opened = os.open

    def counted(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        reads[Path(os.fsdecode(path)).name] += 1
        return opened(path, flags, mode, dir_fd=dir_fd)

    def never(self: Path, *_: object, **__: object) -> str:
        raise AssertionError(f"read_text on {self.name}")

    monkeypatch.setattr(os, "open", counted)
    monkeypatch.setattr(Path, "read_text", never)

    main([*arguments, "--families", "red", "green", "blue"])

    assert reads == {"units.jsonl": 1, "labeler-brief.md": 1, "record.json": 1}


@pytest.mark.parametrize("cap", ["0", "-1"])
def test_chunk_refuses_a_cap_under_one_at_the_parser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cap: str
) -> None:
    """A cap of 0 or -1 is refused by argparse, exit 2, naming the flag and the value; nothing is written."""

    arguments = write_inputs(tmp_path)
    arguments[arguments.index("--cap") + 1] = cap

    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--families", "red", "green", "blue"])

    assert caught.value.code == 2
    assert f"argument --cap: {cap} given, a cap is 1 or more" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_chunk_refuses_an_input_the_system_will_not_let_it_look_at_by_its_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the system refuses the existence check itself, as for a file under a folder it may not search, the parser refuses the input by its name and the system's words, exit 2, never a traceback or the folder."""

    arguments = write_inputs(tmp_path)
    batch = tmp_path / "deep" / "units.jsonl"
    arguments[arguments.index("--batch") + 1] = str(batch)
    stat = Path.stat

    def denied(path: Path, **kwargs: bool) -> object:
        if path == batch:
            raise PermissionError(13, "planted words", "planted path")
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)

    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--families", "red", "green", "blue"])

    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "argument --batch: units.jsonl: Permission denied" in error
    assert str(tmp_path) not in error
    assert "planted" not in error
    assert "Traceback" not in error


@pytest.mark.parametrize(
    "separator", ["\u2028", "\u2029", "\x85"], ids=["U+2028", "U+2029", "U+0085"]
)
def test_a_row_holding_a_line_or_paragraph_separator_in_a_string_is_copied_whole(
    tmp_path: Path, separator: str
) -> None:
    """A batch row holding a line separator, a paragraph separator or a next-line character inside an ignored string field is one row, copied into its chunk as written, since rows end at the newline alone."""

    arguments = write_inputs(tmp_path)
    rows = [
        {
            "session": SESSIONS[0],
            "uuid": uuid_of(1),
            "label": "",
            "leaves": [],
            "note": f"a{separator}b",
        },
        {"session": SESSIONS[1], "uuid": uuid_of(2), "label": "", "leaves": []},
    ]
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (tmp_path / "units.jsonl").write_text(text, encoding="utf-8", newline="")

    main([*arguments, "--families", "red", "green", "blue"])

    assert (tmp_path / "out" / "chunk-01.jsonl").read_bytes() == text.encode("utf-8")
    assert not (tmp_path / "out" / "chunk-02.jsonl").exists()


def test_chunk_refuses_an_out_that_is_a_file_at_the_flag_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An --out that is a regular file is refused at the flag by the house guard, exit 2, the flag and fixed words alone, the file untouched and nothing written beside it; the run once reached the folder's making and refused by the file's name."""

    arguments = write_inputs(tmp_path)
    out = tmp_path / "out.txt"
    out.write_text("keep", encoding="utf-8")
    arguments[arguments.index("--out") + 1] = str(out)
    before = sorted(path.name for path in tmp_path.iterdir())

    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--families", "red", "green", "blue"])

    error = capsys.readouterr().err
    assert caught.value.code == 2
    assert error.splitlines()[-1].endswith("argument --out: a file, not a folder")
    assert str(tmp_path) not in error
    assert out.read_text(encoding="utf-8") == "keep"
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_chunk_refuses_a_cap_that_is_no_integer_without_echoing_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A --cap that is no integer, an absolute path among them, is refused by argparse, exit 2, by the flag alone, the text never echoed."""

    arguments = write_inputs(tmp_path)
    arguments[arguments.index("--cap") + 1] = str(tmp_path / "deep" / "secret")

    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--families", "red", "green", "blue"])

    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "argument --cap: not an integer" in error
    assert str(tmp_path) not in error
    assert not (tmp_path / "out").exists()


def test_chunk_refuses_a_folder_at_a_chunk_files_path_by_its_name_and_writes_nothing(
    tmp_path: Path,
) -> None:
    """A folder already at --out/chunk-01.jsonl makes the first write fail; the refusal is one line naming the file alone with the system's words, exit 1, and no file is written under --out."""

    arguments = write_inputs(tmp_path)
    out = tmp_path / "out"
    (out / "chunk-01.jsonl").mkdir(parents=True)

    refused = refusal([*arguments, "--families", "red", "green", "blue"])

    assert refused == "chunk: chunk-01.jsonl: Is a directory"
    assert str(tmp_path) not in refused
    assert not any(path.is_file() for path in out.rglob("*"))


def test_chunk_refuses_an_unknown_flag_by_its_count_never_echoing_the_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown flag with an absolute path after it is refused by argparse, exit 2, as a count of tokens not shown, the path absent from stderr; nothing is written."""

    arguments = write_inputs(tmp_path)
    unknown = ["--records", str(tmp_path / "deep" / "record.json")]

    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--families", "red", "green", "blue", *unknown])

    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "unrecognized arguments: 2 token(s) not shown" in error
    assert str(tmp_path) not in error
    assert not (tmp_path / "out").exists()


def test_chunk_refuses_a_missing_families_flag_exiting_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --families argparse refuses the run, exit 2, naming the flag; nothing is written."""

    arguments = write_inputs(tmp_path)

    with pytest.raises(SystemExit) as caught:
        main(arguments)

    assert caught.value.code == 2
    assert "the following arguments are required: --families" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_an_empty_out_is_refused_at_the_flag_before_anything_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--out ""` is refused at the flag as no folder, exit 2, value-free, and nothing lands in the working directory: a bare Path once resolved it to the working directory and the chunks were written there."""

    batch = tmp_path / "batch.jsonl"
    batch.write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as caught:
        main(["--batch", str(batch), "--out", "", "--families", "red", "green", "blue"])

    assert caught.value.code == 2
    assert (
        capsys.readouterr()
        .err.splitlines()[-1]
        .endswith("argument --out: an empty name is no folder")
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["batch.jsonl"]

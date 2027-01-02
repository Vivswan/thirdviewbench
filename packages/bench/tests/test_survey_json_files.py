"""The JSON readers over hand-written files on disk: a streamed array, a documents folder, their refusals by name and category, and the file column's id. No network."""

import json
import traceback
from pathlib import Path
from typing import Self

import pytest
from helpers.survey import PINNED

from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.formats import hub, json_files
from thirdviewbench.data.survey.sources.records import RowGroup
from thirdviewbench.testing import options_of, reading, rows_of


def shown(error: BaseException) -> str:
    """The traceback a crash would print for the error, its chained cause or context included."""

    return "".join(traceback.format_exception(error))


@pytest.mark.parametrize(
    ("source", "how", "message"),
    [
        ("example-chat-documents", "missing", "location 1 of 1: no file matches"),
        ("example-chat-array", "missing", "location 1 of 1: missing"),
        ("example-chat-documents", "empty", "document 1: malformed JSON"),
        ("example-chat-array", "empty", "group 1: malformed or cut JSON"),
    ],
)
def test_a_json_location_that_is_missing_or_empty_is_refused_by_position(
    source: str, how: str, message: str, tmp_path: Path
) -> None:
    """A missing file, an unmatched pattern or an empty file once surveyed to zero runs and a published funnel: each is refused before any row.

    A missing one by its position among the source's locations, an empty one by its position among
    the files listed, never a path or a pattern.
    """

    options = options_of(PINNED, source, tmp_path)
    location = Path(options.source.entries[0].path)
    if how == "missing":
        for path in location.parent.glob(location.name):
            path.unlink()
    else:
        for path in location.parent.glob(location.name):
            path.write_text("")

    listed = location.name.replace("*", "0")
    with pytest.raises((OSError, ValueError)) as refused:
        survey(options)

    assert message in str(refused.value)
    assert location.name not in str(refused.value)
    assert listed not in str(refused.value)


def test_a_document_or_element_of_the_wrong_shape_is_refused_without_its_text(
    tmp_path: Path,
) -> None:
    """A list where an object was due, a string element, an empty document and a document of invalid UTF-8 are each refused by position.

    The group's position and the reader's own category, never the listed file, and the traceback a
    crash would print carries none of the file's text.
    """

    marker = "a turn the user wrote to pat@orchard.example.com"
    columns = ("file", "text")
    cases = {
        "list.json": (
            b'["' + marker.encode() + b'"]',
            "the JSON is no object",
            "document",
        ),
        "string.json": (
            b'["' + marker.encode() + b'"]',
            "the JSON is no object",
            "array",
        ),
        "empty.json": (b"", "malformed JSON", "document"),
        "bytes.json": (
            b'{"text": "' + marker.encode() + b' \xff"}',
            "invalid UTF-8",
            "document",
        ),
    }
    for name, (data, category, shape) in cases.items():
        path = tmp_path / name
        path.write_bytes(data)
        group = RowGroup(str(path), 2, 1, len(data))
        reader = (
            json_files.document_rows if shape == "document" else json_files.array_rows
        )

        with pytest.raises(ValueError) as refused:
            list(reader(reading(PINNED, str(path)), group, columns, None))

        where = "document 3" if shape == "document" else "group 3"
        assert str(refused.value) == f"{where}: {category}", name
        assert str(path) not in str(refused.value), name
        assert "orchard" not in shown(refused.value), name


def test_a_streamed_array_yields_whole_elements_and_refuses_a_malformed_one_by_position(
    tmp_path: Path,
) -> None:
    """Streamed in small blocks, each element comes back whole and in order.

    Each malformed file is refused with its group's position and the reader's own category alone,
    no path, no offset, no excerpt, no chained cause, at a small block and at the default one.
    """

    rows = rows_of(PINNED, "example-chat-array")
    path = tmp_path / "rows.json"
    path.write_text(
        " \n[ " + " ,\n ".join(json.dumps(row, indent=1) for row in rows) + "\n ] \n"
    )

    assert (
        list(
            json_files.elements_of(
                reading(PINNED, str(path)), str(path), "group 1", block=7
            )
        )
        == rows
    )

    # An invalid byte on a block boundary is the parser's lexical error, inside one block the decoder's, and
    # the pure-Python backend names a cut array a plain malformed one.
    categories = {
        "inside.json": {"invalid UTF-8", "malformed or cut JSON", "malformed JSON"},
        "object.json": {"the JSON is no list"},
    }
    marker = "a turn the user wrote to pat@orchard.example.com"
    malformed = {
        "comma.json": b'[{"text": "' + marker.encode() + b'"},]',
        "two.json": b'[{"text": "' + marker.encode() + b'"}][{"text": "again"}]',
        "object.json": b'{"text": "' + marker.encode() + b'"}',
        "empty.json": b"",
        "inside.json": b'[{"text": "' + marker.encode() + b' \x80 and \xe2\x82"}]',
        "outside.json": b'[{"text": "' + marker.encode() + b'"} \xc0\xaf]',
    }
    for name, data in malformed.items():
        (tmp_path / name).write_bytes(data)
        allowed = categories.get(name, {"malformed or cut JSON", "malformed JSON"})
        for block in (7, json_files.STREAM_BLOCK):
            with pytest.raises(ValueError) as refused:
                list(
                    json_files.elements_of(
                        reading(PINNED, str(tmp_path / name)),
                        str(tmp_path / name),
                        "group 4",
                        block=block,
                    )
                )
            said = str(refused.value)
            assert said in {f"group 4: {category}" for category in allowed}, (
                name,
                block,
            )
            assert name not in said, (name, block)
            assert "orchard" not in shown(refused.value), (name, block)


@pytest.mark.parametrize(
    ("shape", "where"), [("document", "document 1"), ("array", "group 1")]
)
def test_a_listed_file_the_system_refuses_is_said_by_position_and_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, where: str
) -> None:
    """Opening a listed file once let the system's error escape with the file's path, a stored value.

    A document or an array the system refuses is said by its position and the house's word for
    the failure's kind alone, an injected refusal beneath the boundary since CI runs as root.
    """

    path = tmp_path / "rows.json"
    path.write_text("[]", encoding="utf-8")

    def refusing(location: str) -> object:
        raise PermissionError(13, "Permission denied", location)

    monkeypatch.setattr(hub, "opened", refusing)
    group = RowGroup(str(path), 0, 1, 2)
    read = json_files.document_rows if shape == "document" else json_files.array_rows

    with pytest.raises(OSError, match=rf"^{where}: Permission denied$") as refused:
        list(read(reading(PINNED, str(path)), group, ("id",), None))

    assert str(path) not in str(refused.value)
    assert "rows.json" not in shown(refused.value)


class RefusingBody:
    """A file whose open succeeds and whose every read the system refuses, as a hub file does when the size probe passes and the body's request is denied."""

    def __init__(self, location: str) -> None:
        self.location = location

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        del size
        raise PermissionError(13, "Permission denied", self.location)


@pytest.mark.parametrize(
    ("shape", "where"), [("document", "document 1"), ("array", "group 1")]
)
def test_a_listed_file_whose_body_the_system_refuses_is_said_by_position_and_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, where: str
) -> None:
    """The position refusal once guarded the open alone, so a body read the system refused escaped with the listed path: every read of a listed location, the open and the body, is said by its position and the failure's kind."""

    path = tmp_path / "rows.json"
    path.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(hub, "opened", RefusingBody)
    group = RowGroup(str(path), 0, 1, 2)
    read = json_files.document_rows if shape == "document" else json_files.array_rows

    with pytest.raises(OSError, match=rf"^{where}: Permission denied$") as refused:
        list(read(reading(PINNED, str(path)), group, ("id",), None))

    assert str(path) not in str(refused.value)
    assert "rows.json" not in shown(refused.value)

"""What the tune loop's modules beside this one share.

The one comparison helper every threshold goes through, the file as a command names and opens
it, the path and record guards, the hashes, the one JSON reader every record of the loop goes
through, and the figure cells.

A file a command reads is one value, a GivenPath: the place a line names it by, which is the
argument's own text as given, a fixed name under the loop's root, or a field's place under the
record that names it, never a resolved or a stored path; and the path the read opens. given_path
is the one place an argument's text becomes a place, and every reader, guard and writer here
takes the pair, so no refusal can name a path by itself. The reader parses a file to a document
and validates it; a record that carries its own id is checked over the document as written.
"""

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NamedTuple

from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pydantic_core import to_json

from thirdviewbench.contracts.audit import SHA256
from thirdviewbench.contracts.refusal import (
    Place,
    RefusalError,
    field_place,
    file_place,
    key_place,
    line_place,
    refuse,
)
from thirdviewbench.data.tune.constants import PLACES
from thirdviewbench.readers import unread
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.strict_yaml import validated as under_contract

# The tolerance every threshold comparison allows for floating-point subtraction: two figures within it read as equal, so a gain of exactly a floor never clears it and a gain of exactly a margin always does.
TOLERANCE = 1e-9

# A path part that names Val or the sealed set: the word alone, or the word before a dash, an underscore or a dot, as val-1 or sealed.baseline.
HELD_OUT = re.compile(r"^(val|sealed)(?:[-_.].*)?$", re.IGNORECASE)

# A probability as the command line gives one, read through the records' own bound: in [0, 1], finite.
PROBABILITY = TypeAdapter(Annotated[float, Field(ge=0, le=1)])


class GivenPath(NamedTuple):
    """A file a command reads, as one value: the place a line names it by, and the path the read opens.

    Attributes:
        where: the argument's own text as given, a fixed name under the loop's root, or a field's place under the record that names the file; never a resolved or a stored path.
        path: the resolved path the read opens and a record stores.
    """

    where: Place
    path: Path


def above(value: float, bar: float) -> bool:
    """Whether the value is strictly over the bar, beyond the tolerance: the strict comparisons, a delta over its floor, a score over the incumbent's."""

    return value > bar + TOLERANCE


def at_least(value: float, bar: float) -> bool:
    """Whether the value reaches the bar, within the tolerance: a probability over its bar, a figure over its limit, a gain over its margin."""

    return value >= bar - TOLERANCE


def at_most(value: float, cap: float) -> bool:
    """Whether the value stays within the cap, within the tolerance: a retention under its cap."""

    return value <= cap + TOLERANCE


def below(value: float, line: float) -> bool:
    """Whether the value is strictly under the line, beyond the tolerance: a leaf fallen under the collapse line."""

    return value < line - TOLERANCE


def close(value: float, other: float) -> bool:
    """Whether two figures read as equal, within the tolerance: a number a record copied against the record it was copied from."""

    return abs(value - other) <= TOLERANCE


def given_path(path: Path) -> GivenPath:
    """A path a command was given, as the one value its readers take.

    Its place is the argument's own text and its path the resolved one, so a record stores no
    path that depends on the current folder and no line names the resolved one; the one place an
    argument's text becomes a place.
    """

    return GivenPath(file_place(path), path.resolve())


def probe[T](given: GivenPath, ask: Callable[[Path], T]) -> T:
    """One question to the system about the file given, is_file or exists: an OS error on it, a folder the system refuses to look into among them, is a refusal by the place and the errno's kind, never by the path the system names.

    Raises:
        ValueError: the system refused the question.
    """

    try:
        return ask(given.path)
    except OSError as error:
        refuse(ValueError(f"{given.where}: {why(error)}"))


def is_file_at(given: GivenPath) -> bool:
    """Whether a file is at the place given, asked under the probe's boundary."""

    return probe(given, unread.is_file_at)


def exists_at(given: GivenPath) -> bool:
    """Whether anything is at the place given, asked under the probe's boundary."""

    return probe(given, unread.is_there)


def canonical(name: str, path: Path) -> GivenPath:
    """A file under the loop's root by its fixed `name`, the place a line says it by, and the path the loop gives it."""

    return GivenPath(file_place(name), path)


def under(given: GivenPath, field: str, path: Path) -> GivenPath:
    """A file a record names in one of its fields: its place the record's place and the field, its path resolved from the record's own folder, so no line names the stored path."""

    return GivenPath(field_place(given.where, field), resolved(given.path, path))


def listed(given: GivenPath, field: str, number: int, path: Path) -> GivenPath:
    """A file a record lists under one of its fields, by its number there, counted from one."""

    return GivenPath(
        key_place(field_place(given.where, field), number), resolved(given.path, path)
    )


def existing_file(path: Path) -> GivenPath:
    """A path given to a command that names a file already there, so a missing input is a refusal by the given name and never an empty reading.

    Raises:
        ValueError: nothing is at the path, or it is not a file.
    """

    given = given_path(path)
    if not is_file_at(given):
        raise ValueError(f"{given.where}: no such file")

    return given


def require_record_shape(given: GivenPath, what: str) -> None:
    """Refuse a file given as a JSON record that is no .json file: a units or records file passed by mistake is named by its place; a .json file that is not there or holds no object is the read's refusal.

    Raises:
        ValueError: the suffix is not .json, one line by the place and the kind.
    """

    if given.path.suffix != ".json":
        raise ValueError(f"{given.where}: {what} is a .json file, which this is not")


def record_file(path: Path) -> GivenPath:
    """A path given to a command that names a JSON record file, as the one value its readers take: a .json file, so a units or records file given in its place is refused by the given name before it is read.

    What is at the path is the read's to refuse: this door opens nothing and asks nothing of what
    is there beyond resolving the name.

    Raises:
        ValueError: the given name is no .json name.
    """

    given = given_path(path)
    require_record_shape(given, "a record")

    return given


def require_absent(given: GivenPath, what: str) -> None:
    """Refuse a file already there: what is written once is never written twice.

    Raises:
        ValueError: the path exists.
    """

    if exists_at(given):
        raise ValueError(f"{given.where}: {what} is already there and is written once")


def read_input(given: GivenPath) -> bytes:
    """The bytes of an input file, whole, through the readers' regular-file read, a refusal as one line naming the file by its place and the kind.

    The kind is the errno's words for nothing at the path, a folder there or a denied open, and
    `not a regular file` for a FIFO or a device there.

    Raises:
        ValueError: the file cannot be read, or what is at the path is no regular file.
    """

    try:
        return unread.regular_bytes(given.path)
    except OSError as error:
        refuse(ValueError(f"{given.where}: {why(error)}"))


def document_of(data: bytes | str, where: Place) -> dict[str, object]:
    """The one JSON object the bytes hold, a refusal as one line naming `where` and the kind.

    Raises:
        ValueError: the bytes are no JSON, as pydantic's parser reads them, or hold no object.
    """

    try:
        document = loaded_json(data)
    except JsonLineError as error:
        refuse(ValueError(f"{where}: {error}"))

    if isinstance(document, dict):
        return document

    raise ValueError(f"{where}: no JSON object")


def validated[M: BaseModel](
    model: type[M], document: Mapping[str, object], where: Place
) -> M:
    """The document under the model, a refusal as one line naming `where`, the place by position and the kind, through the repository's renderer, so nothing of the document reaches the line.

    Raises:
        ValueError: the document is outside the model.
    """

    try:
        return under_contract(dict(document), model)
    except RefusalError as error:
        refuse(ValueError(f"{where}: {error}"))


def parsed[M: BaseModel](model: type[M], data: bytes | str, where: Place) -> M:
    """The bytes under the model, through the document step, a refusal as one line naming `where`, the place and the kind.

    Raises:
        ValueError: the bytes are outside the model, or are no JSON object.
    """

    return validated(model, document_of(data, where), where)


def read_record[M: BaseModel](model: type[M], given: GivenPath) -> M:
    """The JSON file given under the model, read whole, a refusal as one line naming the file by its place.

    Raises:
        ValueError: the file is not there or cannot be read, is no JSON object, or is outside the model, named by the file's place and the kind.
    """

    return parsed(model, read_input(given), given.where)


def identity_of_document(document: Mapping[str, object]) -> str:
    """A record's identity over its document as written: the sha256 of its JSON with the id left out, serialized as the record's own dump is, so a document read back and a record dumped give one id."""

    return hashlib.sha256(
        to_json({key: value for key, value in document.items() if key != "id"})
    ).hexdigest()


def identified_document(given: GivenPath, what: str) -> dict[str, object]:
    """The JSON file given as a document, its id verified over the document as written; an id that is no sha256 is left to the model to refuse by place.

    Raises:
        ValueError: the file is not there or cannot be read, is no JSON object, or its id is not the document's own sha256, named by the file's place.
    """

    document = document_of(read_input(given), given.where)
    recorded = document.get("id")
    if isinstance(recorded, str) and re.fullmatch(SHA256, recorded):
        own = identity_of_document(document)
        if recorded != own:
            raise ValueError(
                f"{given.where}: {what} record's id is not its own sha256 ({recorded[:12]} "
                f"where its bytes give {own[:12]}): the record has changed since it was written"
            )

    return document


def read_identified[M: BaseModel](model: type[M], given: GivenPath, what: str) -> M:
    """The JSON file given under the model, its id verified over the document as written.

    Raises:
        ValueError: the file is not there or cannot be read, its id is not the document's own sha256, or it is outside the model, named by the file's place.
    """

    return validated(model, identified_document(given, what), given.where)


def write_record(path: Path, record: BaseModel) -> None:
    """The record as indented JSON at `path`, the folders above it made."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")


def write_record_once(given: GivenPath, record: BaseModel, what: str) -> None:
    """The record as indented JSON at the file given through an exclusive create, so what is written once is never written twice, not even by two overlapping writes.

    Raises:
        ValueError: the path exists.
    """

    try:
        given.path.parent.mkdir(parents=True, exist_ok=True)
        with given.path.open("x", encoding="utf-8") as file:
            file.write(record.model_dump_json(indent=2) + "\n")
    except FileExistsError:
        refuse(
            ValueError(f"{given.where}: {what} is already there and is written once")
        )
    except OSError as error:
        refuse(ValueError(f"{given.where}: {why(error)}"))


def parse_lines[M: BaseModel](model: type[M], data: bytes, where: Place) -> list[M]:
    """Every line of a JSON lines file under the model, a line of JSON whitespace alone skipped and its number used up.

    Raises:
        ValueError: a line is no JSON or is outside the model, named by `where`, the line number, the place and the kind.
    """

    return [
        parsed(model, line, line_place(where, number))
        for number, line in lines_of(data)
    ]


def read_lines[M: BaseModel](model: type[M], given: GivenPath) -> list[M]:
    """Every line of the JSON lines file given under the model, read whole, an empty list when the file is not there yet.

    Raises:
        ValueError: the file cannot be read, or a line is no JSON or is outside the model, named by the file's place and the line number.
    """

    if not exists_at(given):
        return []

    return parse_lines(model, read_input(given), given.where)


def append_line(path: Path, record: BaseModel) -> None:
    """The record as one JSON line at the end of `path`, the folders above it made."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(record.model_dump_json() + "\n")


def sha256_of_text(text: str) -> str:
    """The sha256 of the text's UTF-8 bytes, lowercase hex."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def identity_of(record: BaseModel) -> str:
    """A record's own identity: the sha256 of its JSON with its id field left out, over its dump as a document, the one form a record read back is checked in, so any other field changed is another identity."""

    return identity_of_document(record.model_dump(mode="json"))


def probability_of_text(text: str, what: str) -> float:
    """A probability from the command line, in [0, 1] and finite, through the records' own bound.

    Raises:
        ValueError: the text is no such number, named with what it was given as.
    """

    try:
        return PROBABILITY.validate_python(text)
    except ValidationError:
        refuse(ValueError(f"{what}: not a probability in [0, 1]"))


def sha256_of(path: Path) -> str:
    """The sha256 of the file's bytes, lowercase hex, through the readers' regular-file read.

    Raises:
        OSError: the file cannot be read, or what is at the path is no regular file.
    """

    return hashlib.sha256(unread.regular_bytes(path)).hexdigest()


def sha256_at(given: GivenPath) -> str:
    """The sha256 of the bytes of a file given, lowercase hex, a file that cannot be read refused by its place and the errno's kind.

    Raises:
        ValueError: the file cannot be read.
    """

    try:
        return sha256_of(given.path)
    except OSError as error:
        refuse(ValueError(f"{given.where}: {why(error)}"))


def now() -> str:
    """The instant, in UTC to the second, as the records stamp themselves."""

    return datetime.now(UTC).replace(microsecond=0).isoformat()


def held_out_parts(path: Path) -> list[str]:
    """The parts of the path that name Val or the sealed set, empty when none does."""

    return [part for part in path.resolve().parts if HELD_OUT.fullmatch(part)]


def require_tune_side(*files: GivenPath) -> None:
    """Refuse a file with Val or the sealed set in any part of its path: what reaches a proposer comes from Tune alone.

    Raises:
        ValueError: a path names Val or the sealed set, one line by the file's place.
    """

    for given in files:
        parts = held_out_parts(given.path)
        if parts:
            raise ValueError(
                f"{given.where}: sits under a Val or Sealed folder, which never reaches a "
                "proposer"
            )


def pinned_path(text: str) -> Path:
    """The file a record's path names, to open and hash."""

    return Path(text)


def resolved(base: Path, path: Path) -> Path:
    """A path a record names, normalized: an absolute path resolved, a relative one from the record's own folder.

    So two spellings of one file compare equal.
    """

    full = path if path.is_absolute() else base.parent / path

    return pinned_path(str(full.resolve()))


def key_values[K: str](
    texts: Sequence[str], keys: Iterable[K], what: str
) -> dict[K, str]:
    """The `key=value` arguments as a table over some of `keys`, each at most once.

    Raises:
        ValueError: an argument has no `=`, or names a key outside `keys` or a second time.
    """

    wanted = list(keys)
    table: dict[K, str] = {}
    for text in texts:
        key, equals, value = text.partition("=")
        if equals == "" or key not in wanted:
            raise ValueError(
                f"{what}: {text!r} is not one of {', '.join(wanted)} followed by =value"
            )

        known = next(known for known in wanted if known == key)
        if known in table:
            raise ValueError(f"{what}: {key} given twice")

        table[known] = value

    return table


def complete[K: str, V](table: dict[K, V], keys: Iterable[K], what: str) -> dict[K, V]:
    """The table once every key is in it.

    Raises:
        ValueError: a key is missing.
    """

    missing = [key for key in keys if key not in table]
    if missing:
        raise ValueError(f"{what}: missing {', '.join(missing)}")

    return table


def cell(figure: float | None) -> str:
    """A figure to PLACES, a dash where it is undefined."""

    if figure is None:
        return "-"

    return f"{figure:.{PLACES}f}"


def yes_no(flag: bool) -> str:
    """A flag as the tables print it."""

    return "yes" if flag else "no"


def json_text(value: object) -> str:
    """A value as indented JSON, for a brief's field."""

    return dumps(value, indent=2, sort_keys=False)

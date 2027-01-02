"""The labeling kit's shared plumbing: the refusal, the probe every touch of an input runs inside, the readers built on it, each reading its file once, the batch's unit row, and the argparse type for an input file.

The refusal names a file by its name alone, never its folder. The probe turns every failure of a
filesystem call, a decode, a JSON parse, a validation or an existence check into such a refusal by
its kind: the system's words, the codec's byte, the parser's character, the contract's renderer with
a declared field by name and a key the file wrote by its position, never the file's text. A reader
reads its file once, as bytes, and hands on those bytes, their sha256 and their text as Python's text
mode decodes them, newlines translated, so every hash the kit records is of the bytes it read. Every write goes through the probe too, so a
folder at an output's path ends in one line by the output's name.
"""

import argparse
import hashlib
import io
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import NamedTuple, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from thirdviewbench.arguments import why
from thirdviewbench.contracts.refusal import (
    RefusalError,
    error_kind,
    first_problem,
    refuse,
)
from thirdviewbench.contracts.sessions import HarnessSessionId
from thirdviewbench.readers.json_text import JSONDecodeError, JSONTextError, json_value
from thirdviewbench.readers.unread import found_at, is_there, regular_bytes

# A unit as the batch and the families name it.
UnitKey = tuple[str, str]


class Identified(Protocol):
    """A row that names its unit, as every row the kit reads or writes does."""

    session: str
    uuid: str


class Named(Protocol):
    """What a refusal names a file by: a Path as the command was given it, or a GivenFile; never a resolved path."""

    @property
    def name(self) -> str: ...


class InputRefusalError(ValueError):
    """An input refused by place and fault, built by at() for a file or under() for a flag, so no site puts a path into words itself; the contracts' RefusalError is another thing, one record outside its contract."""

    @classmethod
    def at(cls, file: Named, fault: str, line: int | None = None) -> Self:
        """The refusal of `file`, named by its name alone, at its 1-based `line` when one is at fault, for `fault`, words that carry no row text."""

        place = file.name if line is None else f"{file.name}:{line}"

        return cls(f"{place}: {fault}")

    @classmethod
    def under(cls, flag: str, fault: str) -> Self:
        """The refusal of what the command-line `flag` was given, for `fault`."""

        return cls(f"{flag}: {fault}")


class Parser(argparse.ArgumentParser):
    """The kit's argument parser: argparse with no abbreviation of a flag, and its messages with no argv token in them, the unrecognized ones counted and never shown, since a token may be a path."""

    def __init__(self, prog: str | None = None, description: str | None = None) -> None:
        super().__init__(prog=prog, description=description, allow_abbrev=False)

    # argparse overloads parse_args on the namespace given; the kit hands none, so one shape stands for the stdlib's three.
    def parse_args(  # ty: ignore[incompatible-method-override]
        self,
        args: Sequence[str] | None = None,
        namespace: None = None,
    ) -> argparse.Namespace:
        """The arguments parsed, an unrecognized token refused by argparse's usage and its count alone, exit 2."""

        parsed, unknown = self.parse_known_args(args, namespace)
        if unknown:
            self.error(f"unrecognized arguments: {len(unknown)} token(s) not shown")

        return parsed


@dataclass(frozen=True)
class GivenFile:
    """A file as the command was given it, one value: the name every line says it by, and the path the read opens, every symlink followed; a reader or a refusal below takes its words from the name, never from the file an alias points at.

    Attributes:
        name: the argument's own basename.
        path: the resolved path.
    """

    name: str
    path: Path


class Input(NamedTuple):
    """One input as read once: the file as given, its bytes, their sha256, and their text as Python's text mode decodes them."""

    file: GivenFile
    data: bytes
    sha256: str
    text: str


class BatchUnit(BaseModel):
    """One row of the batch's unlabeled units file: the unit's identity, its placeholder fields left unread."""

    model_config = ConfigDict(extra="ignore")

    session: HarnessSessionId = Field(
        description="The session id, as the units contract carries it."
    )
    uuid: HarnessSessionId = Field(description="The turn's uuid.")


def key_of(row: Identified) -> UnitKey:
    """The unit a row names, as every file of the kit names one."""

    return (row.session, row.uuid)


def digest(data: bytes) -> str:
    """The sha256 of `data`, lowercase hex."""

    return hashlib.sha256(data).hexdigest()


@contextmanager
def probed(file: Named, line: int | None = None) -> Generator[None]:
    """The boundary of every touch of an input: a failure inside is refused at `file`, and at `line` when given, by its kind and never by the file's text or its path.

    An OSError by the system's words; a UnicodeDecodeError by the first bad byte; a JSONDecodeError by
    the character; a JSONTextError by the loader's kind, a nesting past its levels, an integer past
    its digits or a number outside float's range; a ValidationError that reached here by its type
    alone, the readers rendering one by position themselves.
    """

    try:
        yield
    except InputRefusalError:
        raise
    except UnicodeDecodeError as error:
        refuse(
            InputRefusalError.at(
                file, f"not UTF-8: {error.reason} at byte {error.start}", line
            )
        )
    except JSONDecodeError as error:
        refuse(InputRefusalError.at(file, f"not JSON at character {error.pos}", line))
    except RefusalError as error:
        refuse(
            InputRefusalError.at(
                file, f"outside the contract: {error_kind(error.error)}", line
            )
        )
    except ValidationError as error:
        refuse(
            InputRefusalError.at(
                file, f"outside the contract: {error_kind(error)}", line
            )
        )
    except JSONTextError as error:
        refuse(InputRefusalError.at(file, error.kind, line))
    except OSError as error:
        refuse(InputRefusalError.at(file, why(error), line))


def read_input(file: GivenFile) -> Input:
    """`file` read once at its resolved path: its bytes, their sha256, and their text as Python's text mode decodes them, newlines translated; a refusal names it as given."""

    with probed(file):
        data = regular_bytes(file.path)
        text = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()

    return Input(file, data, digest(data), text)


def resolved(file: Path) -> Path:
    """`file` with every symlink followed, for the open and the pin lookup alone; every line names the file as given."""

    with probed(file):
        return file.resolve(strict=True)


def given(file: Path) -> GivenFile:
    """The file argument as the readers take it: named as given, opened as resolved, made once at the door.

    Raises:
        InputRefusalError: the path cannot be resolved, named as given and by the kind.
    """

    return GivenFile(file.name, resolved(file))


def present(file: Path) -> bool:
    """Whether anything is at `file`."""

    with probed(file):
        return is_there(file)


def parsed[Record: BaseModel](
    model: type[Record],
    source: Input,
    text: str | None = None,
    line: int | None = None,
) -> Record:
    """`source`'s text, or the `text` of its `line` when the source is JSON Lines, as one document under `model`, a problem rendered by position."""

    with probed(source.file, line):
        document = json_value(source.text if text is None else text)
        try:
            return model.model_validate(document)
        except RefusalError as error:
            refuse(
                InputRefusalError.at(
                    source.file, first_problem(error.error, document, model), line
                )
            )
        except ValidationError as error:
            refuse(
                InputRefusalError.at(
                    source.file, first_problem(error, document, model), line
                )
            )


def numbered_lines(source: Input) -> list[tuple[int, str]]:
    """The lines of `source` that are not blank, each with its 1-based number: the text split on the newline alone, since a line or paragraph separator inside a JSON string is part of its row."""

    lines = enumerate(source.text.split("\n"), 1)

    return [(number, line) for number, line in lines if line.strip()]


def rows_of[Record: BaseModel](
    model: type[Record], source: Input
) -> list[tuple[int, Record]]:
    """The rows of the JSON Lines `source` under `model`, each with its 1-based line, blank lines skipped."""

    return [
        (number, parsed(model, source, line, number))
        for number, line in numbered_lines(source)
    ]


def read_batch(source: Input) -> list[BatchUnit]:
    """The batch's units in file order.

    Raises:
        InputRefusalError: no unit at all, or a unit listed twice, by line.
    """

    units: list[BatchUnit] = []
    seen: set[UnitKey] = set()
    for number, unit in rows_of(BatchUnit, source):
        if key_of(unit) in seen:
            raise InputRefusalError.at(
                source.file, f"unit {unit.session} {unit.uuid} is listed twice", number
            )

        seen.add(key_of(unit))
        units.append(unit)

    if not units:
        raise InputRefusalError.at(source.file, "no unit listed")

    return units


def made_folder(folder: Path) -> None:
    """`folder` made, with its parents, or left as the folder it is.

    Raises:
        InputRefusalError: the system refused, as for a file already at the path, by its words and the folder's name alone.
    """

    with probed(folder):
        folder.mkdir(parents=True, exist_ok=True)


def write_file(file: Path, data: bytes) -> None:
    """`data` written to `file`, whole.

    Raises:
        InputRefusalError: the system refused, as for a folder at the path, by its words and the file's name alone.
    """

    with probed(file):
        file.write_bytes(data)


def integer(text: str) -> int:
    """An integer argument, refused without its text echoed, which argparse's own int type would print.

    Raises:
        argparse.ArgumentTypeError: the text is no integer.
    """

    try:
        return int(text)
    except ValueError:
        refuse(argparse.ArgumentTypeError("not an integer"))


def existing_file(text: str) -> Path:
    """A path argument that names a file already there, so a missing input is refused at the parser and never an empty reading.

    Raises:
        argparse.ArgumentTypeError: nothing is at the path, what is there is no regular file (a FIFO
            or a folder among them), or the system refused to look, the file named by its name alone and the kind.
    """

    path = Path(text)
    try:
        with probed(path):
            found = found_at(path)
    except InputRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))

    if found is None:
        raise argparse.ArgumentTypeError(
            f"{InputRefusalError.at(path, 'no such file')}"
        )

    if not S_ISREG(found.st_mode):
        raise argparse.ArgumentTypeError(
            f"{InputRefusalError.at(path, 'not a regular file')}"
        )

    return path

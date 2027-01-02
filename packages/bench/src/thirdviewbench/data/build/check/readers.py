"""The root check's readers of a record's text: the layout pattern and contract a path sits under, a text on one line, a file under its contract, every file a contract reads, and a path's source folder."""

from pathlib import Path

import yaml
from pydantic import BaseModel

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.build.check.records import LAYOUT
from thirdviewbench.data.build.folder.listing import Listing, Relative
from thirdviewbench.readers.strict_yaml import parsed, refusal


def pattern_of(relative: Relative) -> str | None:
    """The LAYOUT pattern the path sits under, None for a path the layout does not name."""

    for pattern in LAYOUT:
        if relative.full_match(pattern):
            return pattern

    return None


def contract_of(relative: Relative) -> type[BaseModel] | None:
    """The contract that reads the file, None for a file no contract reads or the layout does not name."""

    pattern = pattern_of(relative)
    if pattern is None:
        return None

    return LAYOUT[pattern]


def one_line(text: str) -> str:
    """The text with every line break as one space, its other whitespace kept: a tier as typed keeps the spaces of its name, and no text spans two lines."""

    return " ".join(text.splitlines())


def parsed_record(path: Path, model: type[BaseModel]) -> BaseModel:
    """The file under its contract, as YAML through the strict loader.

    Raises:
        RefusalError: the contract refuses the document.
        yaml.YAMLError: the loader refuses the file.
    """

    return parsed(path, model)


def parsed_files(
    root: Path, listing: Listing
) -> tuple[dict[Relative, BaseModel], list[str]]:
    """Every file a contract reads, parsed once: the records by relative path, and one line per file the loader or its contract refuses."""

    records: dict[Relative, BaseModel] = {}
    problems = []
    for relative in listing.files:
        model = contract_of(relative)
        if model is None:
            continue

        try:
            with placed_at(str(relative)):
                records[relative] = parsed_record(root / relative, model)
        except (RefusalError, yaml.YAMLError) as error:
            problems.append(f"{relative}: {refusal(error)}")
        except ValueError as error:
            problems.append(f"{relative}: {error}")

    return records, problems


def source_of(relative: Relative) -> Relative:
    """The source folder a path under sources/<source>/ sits in, relative to the root."""

    return Relative(Path(*relative.parts[:2]))

"""The YAML documents the tier holds, source.yaml, LICENSE.md and tier.yaml: dumped in the tier's form and read back before they are trusted."""

import yaml
from pydantic import BaseModel

from thirdviewbench.contracts.build import NamedAgenticSource, NamedChatSource
from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import AgenticSource, ChatSource, Source
from thirdviewbench.readers.strict_yaml import loaded_yaml, mark_of, placed


def first_difference(
    fields: list[str], written: dict[str, object], read: object
) -> str:
    """The top-level field where what was read back differs from what was written, by its position among the contract's `fields`, never by a key, which a stored file may give.

    A field that is a list of the input's own items is said with the position of the first
    differing item.
    """

    if not isinstance(read, dict):
        return ""

    for position, key in enumerate(fields, 1):
        value, other = written.get(key), read.get(key)
        if value == other:
            continue

        place = f"field {position} of {len(fields)}"
        if (
            isinstance(value, list)
            and isinstance(other, list)
            and len(value) == len(other)
        ):
            for index, (mine, theirs) in enumerate(zip(value, other, strict=True), 1):
                if mine != theirs:
                    return f"{place}, item {index}"

        return place

    return ""


class IndentedDumper(yaml.SafeDumper):
    """The safe dumper with every block sequence indented under its key, as the fleet's yamllint reads YAML (indent-sequences); PyYAML's own writes a sequence at its key's indentation."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:  # noqa: ARG002
        """Indent the nested block as a mapping would be, never indentless, whatever the emitter asks."""

        super().increase_indent(flow, False)


def yaml_bytes(document: BaseModel) -> bytes:
    """The document as the tier's YAML: the contract's field order, block style, sequences indented under their keys, non-ASCII and control characters escaped, read back here before it is trusted, so the check's loader reads exactly what was written.

    Raises:
        UnwritableError: the loader does not read the bytes, or reads something else back, named by the top-level field.
    """

    written = document.model_dump(mode="json")
    data = yaml.dump(
        written, Dumper=IndentedDumper, sort_keys=False, allow_unicode=False
    ).encode("utf-8")
    try:
        read = loaded_yaml(data)
    except yaml.YAMLError:
        refuse(UnwritableError(""))

    if read != written:
        fields = list(type(document).model_fields)
        raise UnwritableError(first_difference(fields, written, read))

    return data


def source_document(
    named: NamedChatSource | NamedAgenticSource,
) -> ChatSource | AgenticSource:
    """source.yaml's document: the named source without its name and license text."""

    fields = named.model_dump(exclude={"name", "license_text"})

    return Source.model_validate(fields).root


def license_bytes(named: NamedChatSource | NamedAgenticSource) -> bytes:
    """LICENSE.md's bytes: the license text as given."""

    return named.license_text.encode("utf-8")


def stored_refusal(error: RefusalError | yaml.YAMLError) -> str:
    """Why a stored file was refused, with none of its bytes: pydantic's location and type under the reader's refusal, or the YAML error's kind at its line and column, never the parser's words, which quote the text."""

    if isinstance(error, RefusalError):
        return stored_detail(error)

    kind = type(error).__name__
    if isinstance(error, yaml.MarkedYAMLError):
        return placed(kind, mark_of(error))

    return f"YAML: {kind}"


class UnwritableError(ValueError):
    """A document whose YAML would not read back as written: the top-level field that differs, by its position among the contract's fields, or no place at all when the YAML does not read.

    A field that is a list of the input's own items carries the differing item's position too.
    """

    def __init__(self, place: str) -> None:
        super().__init__(place)
        self.place = place

    def detail(self, what: str) -> str:
        """The problem's detail for the document `what`: the field by position, never a key a stored file gave, or that it does not read back at all."""

        if self.place == "":
            return f"the {what} does not read back as YAML"

        return f"the {what}'s text at {self.place} does not survive the YAML round trip"

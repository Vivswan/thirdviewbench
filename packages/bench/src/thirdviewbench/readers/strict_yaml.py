"""One tier file read as YAML through a strict loader and under its contract, and why a file was refused, as lines that never carry the file's text: what the root check, the profile check and the survey's YAML reader share."""

import builtins
import re
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError
from yaml.constructor import ConstructorError
from yaml.reader import ReaderError

from thirdviewbench.contracts.refusal import CONVERSION_FAULTS, RefusalError, refuse

# A merge key folds other mappings into this one before any key is checked, so no tier file may hold one.
MERGE_TAG = "tag:yaml.org,2002:merge"

# The tag a mapping key's own text must resolve to: these files have plain string keys and nothing else.
STR_TAG = "tag:yaml.org,2002:str"

# A code point of the surrogate range, which a quoted \u escape writes into a scalar and no UTF-8 writer carries.
SURROGATE = re.compile("[\ud800-\udfff]")


class LoaderReason(StrEnum):
    """Every reason this loader refuses a node for, each one fixed sentence; a {0} slot takes a word of LOADER_WORDS alone, a YAML tag of the safe schema or a Python exception's name."""

    MERGE_KEY = "the merge key << is not allowed"
    KEY_NOT_PLAIN = "a mapping key must be a plain string"
    KEY_AGAIN = "a key given twice"
    UNBUILDABLE = "a {0} value could not be built from its text"
    UNKNOWN_TAG = "a tag the loader does not know"
    NOT_A_SCALAR = "a scalar tag over a mapping or a sequence"
    SURROGATE = "a surrogate code point"
    READER_RAISED = "the reader raised {0}"


# The words a LoaderReason's slot may take: the safe schema's tags in their short form, and the names of Python's own exceptions.
LOADER_WORDS = frozenset(
    tag.replace("tag:yaml.org,2002:", "!!", 1)
    for tag in yaml.SafeLoader.yaml_constructors
    if tag is not None
) | frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
)


class StrictLoaderError(ConstructorError):
    """A refusal of this loader's own, a LoaderReason at a mark, whose problem names no text of the file and so is printed whole; PyYAML's own errors are printed by kind and mark alone, since their words may quote the file.

    Raises:
        TypeError: a reason outside LoaderReason, or a slot word outside LOADER_WORDS.
    """

    problem: str

    def __init__(
        self, reason: LoaderReason, mark: yaml.Mark | None, word: str | None = None
    ) -> None:
        if not isinstance(reason, LoaderReason):
            raise TypeError(
                "a loader refusal's reason is a member of LoaderReason, never text"
            )

        if ("{0}" in reason.value) != (word is not None) or (
            word is not None and word not in LOADER_WORDS
        ):
            raise TypeError(
                "a loader refusal's slot takes a word of LOADER_WORDS, one per slot"
            )

        self.reason = reason
        problem = reason.value if word is None else reason.value.format(word)
        super().__init__(None, None, problem, mark)


class StrictLoader(yaml.SafeLoader):
    """yaml's SafeLoader, refusing what the base loader would fold, read as one key, merge with the last value winning, or quote.

    Refused, each at its mark and never by the file's text: a merge key, a key that is no plain string, a key
    given twice, named at the mark of the repeated key as composed (an alias repeat at its anchor's), a tagged
    scalar its constructor cannot build, a tag it does not know, and a scalar holding a surrogate code point.
    """

    def construct_object(self, node: yaml.Node, deep: bool = False) -> object:
        """The node's value, a tagged scalar its constructor cannot build refused at the node's mark by its tag alone, never by its text.

        PyYAML's constructors raise assorted built-in errors on a tagged scalar whose text does not fit its tag,
        IndexError from !!int "", AttributeError from !!timestamp bad, KeyError from !!bool maybe, each carrying
        the text. Every node is built through this method, so it is the one boundary around them.

        Raises:
            StrictLoaderError: at the node's mark, naming the tag.
        """

        try:
            return super().construct_object(node, deep=deep)
        except yaml.YAMLError:
            raise
        except CONVERSION_FAULTS:
            # The constructor's own int(), float(), datetime() or table refused the admitted scalar: said by the tag at the node's mark.
            kind = node.tag.replace("tag:yaml.org,2002:", "!!", 1)
            refuse(StrictLoaderError(LoaderReason.UNBUILDABLE, node.start_mark, kind))

    def construct_unknown(self, node: yaml.Node) -> object:
        """A node under a tag the loader has no constructor for, refused at its mark by that fact alone, never by the tag's text, which is the file's own.

        Raises:
            StrictLoaderError: at the node's mark.
        """

        raise StrictLoaderError(LoaderReason.UNKNOWN_TAG, node.start_mark)

    def construct_scalar(self, node: yaml.Node) -> str:
        """The scalar's text, refused at its mark when the node is no scalar or when a quoted escape wrote a surrogate code point into it.

        A !!str over a mapping would otherwise read as its value key's text, past the key checks; a
        surrogate code point passes every reader, and the contract would refuse it by place where
        the loader says its mark.

        Raises:
            StrictLoaderError: at the node's mark.
        """

        if not isinstance(node, yaml.ScalarNode):
            raise StrictLoaderError(LoaderReason.NOT_A_SCALAR, node.start_mark)

        text: str = super().construct_scalar(node)
        if SURROGATE.search(text):
            raise StrictLoaderError(LoaderReason.SURROGATE, node.start_mark)

        return text

    def construct_mapping(
        self, node: yaml.Node, deep: bool = False
    ) -> dict[object, object]:
        """The node's mapping, every key a plain string given once and none a merge key. A node that is no mapping is the base loader's refusal."""

        if isinstance(node, yaml.MappingNode):
            self.refuse_unfit_keys(node)

        return super().construct_mapping(node, deep=deep)

    def plain_string(self, key_node: yaml.Node) -> bool:
        """Whether the key is a scalar whose node tag is the string tag and whose own text, under its style, resolves to it too.

        The composed node keeps a resolved tag and not whether it was explicit, so !!str over string text passes
        as that string, while !!str over true, !!binary, and a plain true, 7, ~ or = do not.
        """

        if not isinstance(key_node, yaml.ScalarNode):
            return False

        plain = key_node.style is None
        resolved = self.resolve(yaml.ScalarNode, key_node.value, (plain, not plain))

        return key_node.tag == resolved == STR_TAG

    def refuse_unfit_keys(self, node: yaml.MappingNode) -> None:
        """Raise on the first merge key, key that is no plain string, or key given twice, read from the key nodes before the base loader constructs or folds anything.

        Two spellings of one non-string key, true and True, or a tagged key beside its plain text, would read
        as two texts here and one key after construction. Every key that passes is the string of its own text,
        so the text test finds every duplicate, which is named by its mark alone, the text being the file's own.

        Raises:
            StrictLoaderError: at the offending key's mark.
        """

        seen: set[str] = set()
        for key_node, _ in node.value:
            if key_node.tag == MERGE_TAG:
                raise StrictLoaderError(LoaderReason.MERGE_KEY, key_node.start_mark)

            if not self.plain_string(key_node):
                raise StrictLoaderError(LoaderReason.KEY_NOT_PLAIN, key_node.start_mark)

            if key_node.value in seen:
                raise StrictLoaderError(LoaderReason.KEY_AGAIN, key_node.start_mark)

            seen.add(key_node.value)


# A tag no constructor claims falls to this entry of the loader's table, the one place every unknown tag reaches.
StrictLoader.add_constructor(None, StrictLoader.construct_unknown)


def loaded_yaml(data: bytes) -> object:
    """The one document of the bytes, through StrictLoader, the one place the loader is entered.

    Raises:
        yaml.YAMLError: the reader, the scanner, the parser or a constructor refused the bytes: PyYAML's own error,
            or a built-in one such as the ValueError a quoted escape past the code space raises in the scanner,
            raised as a StrictLoaderError at the reader's mark, by kind.
    """

    loader = StrictLoader(data)
    try:
        return loader.get_single_data()
    except yaml.YAMLError:
        raise
    except CONVERSION_FAULTS as error:
        # A conversion, or a recursion past the interpreter's limit in the scanner or the composer, said by the class's name, one of Python's own.
        refuse(
            StrictLoaderError(
                LoaderReason.READER_RAISED, loader.get_mark(), type(error).__name__
            )
        )
    finally:
        loader.dispose()


def validated[Record: BaseModel](
    document: object,
    model: type[Record],
    strict: bool | None = None,
    context: dict[str, object] | None = None,
) -> Record:
    """The document under its contract, as the contract configures strictness or strictly when asked, so no value is recast on the way in.

    Args:
        document: the document validated.
        model: the contract.
        strict: strictness when the contract's own is not the one wanted.
        context: what the contract's validators read, a read-back's marker among them; None for none.

    Raises:
        RefusalError: the contract refuses the document, which is kept so a stray key is named by its place; pydantic's own error is kept on it and chained to nothing, since its text quotes the input.
    """

    try:
        return model.model_validate(document, strict=strict, context=context)
    except ValidationError as error:
        refuse(RefusalError(error, document, model))


def parsed[Record: BaseModel](path: Path, model: type[Record]) -> Record:
    """The file under its contract, as YAML through StrictLoader.

    Raises:
        RefusalError: the contract refuses the file, the document kept so a stray key is named by its place.
        yaml.YAMLError: the file does not load as YAML.
    """

    return validated(loaded_yaml(path.read_bytes()), model)


def mark_of(error: yaml.MarkedYAMLError) -> yaml.Mark | None:
    """Where the error sits: its problem's mark, or its context's where PyYAML set that alone, as it does for a sexagesimal int past 1000 places."""

    if error.problem_mark is not None:
        return error.problem_mark

    return error.context_mark


def placed(kind: str, mark: yaml.Mark | None) -> str:
    """A YAML refusal as one line: the kind, at its line and column where a mark is there."""

    if mark is None:
        return f"YAML: {kind}"

    return f"YAML: {kind} at line {mark.line + 1}, column {mark.column + 1}"


def refusal(error: RefusalError | yaml.YAMLError) -> str:
    """Why a file was refused: the contract's first problem at its location, the strict loader's own problem at its mark, or PyYAML's error by its kind at its mark or position, never its words, which may quote the file.

    Raises:
        TypeError: anything else, a bare ValidationError among it, which carries no document and so no place for a key.
    """

    if isinstance(error, RefusalError):
        return str(error)

    if not isinstance(error, yaml.YAMLError):
        raise TypeError(
            "a refusal is a RefusalError or a YAML error: validate through validated()"
        )

    if isinstance(error, StrictLoaderError):
        return placed(error.problem, mark_of(error))

    if isinstance(error, yaml.MarkedYAMLError):
        return placed(type(error).__name__, mark_of(error))

    if isinstance(error, ReaderError):
        return f"YAML: ReaderError, {error.reason} at position {error.position}"

    return f"YAML: {type(error).__name__}"


def refusals(error: RefusalError | yaml.YAMLError) -> list[str]:
    """Why a file was refused, every problem: each of the contract's at its location, or the one line of refusal()."""

    if isinstance(error, RefusalError):
        return error.problems()

    return [refusal(error)]

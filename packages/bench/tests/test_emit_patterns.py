"""The emitted schemas' patterns against the contract's engine where JavaScript's whitespace class parts from it.

JavaScript's whitespace class holds U+FEFF and lacks U+0085 where pydantic's engine reads
Unicode's White_Space, so a pattern emitted with a whitespace escape in it reads one way under the
contract and another under Ajv. The emitter spells every such pattern out as the code points, from
one declared list.
"""

import re

import pytest

from thirdviewbench.contracts.embed import EmbedRequest
from thirdviewbench.contracts.emit import AJV_MODEL_ID, SCHEMAS, for_ajv
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.sessions import Tail

# A whitespace escape in a pattern, which JavaScript and the contract's engine read apart.
WHITESPACE_ESCAPE = re.compile(r"\\[sS]")


def patterns_of(schema: object) -> list[str]:
    """Every pattern the schema carries, at any depth, in document order."""

    if isinstance(schema, list):
        return [pattern for item in schema for pattern in patterns_of(item)]

    if not isinstance(schema, dict):
        return []

    found = [schema["pattern"]] if isinstance(schema.get("pattern"), str) else []

    return found + [
        pattern for value in schema.values() for pattern in patterns_of(value)
    ]


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("a\ufeffb", True),
        ("a\x85b", False),
        ("a b", False),
        ("a\x1cb", False),
        ("a\n", False),
    ],
    ids=[
        "U+FEFF inside",
        "U+0085 inside",
        "a space inside",
        "U+001C inside",
        "a trailing newline",
    ],
)
def test_the_model_id_pattern_reads_the_same_under_pydantic_and_the_emitted_schema(
    text: str, accepted: bool
) -> None:
    """The emitted schema spells the model id's pattern as the code points the contract's engine means, so Ajv's verdict on Tail.model, the one emitted id, is pydantic's on every ModelId, EmbedRequest.model read here for the contract's verdict.

    Under the contract's own spelling Ajv refused an id holding U+FEFF that pydantic takes and
    took one holding U+0085 that pydantic refuses. The spelled pattern reads the same under
    Python's re as a full match, which this checks beside the contract; a search would take a
    trailing newline before the closing anchor, which neither engine does.
    """

    tail = for_ajv(Tail.model_json_schema())
    document = {"id": "r", "texts": ["t"], "model": text}

    assert AJV_MODEL_ID in patterns_of(tail["properties"]["model"])
    assert (re.fullmatch(AJV_MODEL_ID, text) is not None) == accepted
    if accepted:
        assert EmbedRequest.model_validate(document).model == text
        return

    with pytest.raises(RefusalError):
        EmbedRequest.model_validate(document)


def test_no_emitted_pattern_carries_a_whitespace_escape_for_ajv_to_read_its_own_way() -> (
    None
):
    """A new field whose pattern carries a whitespace escape would reach Ajv under JavaScript's class without this pin: over every schema the emitter writes, no pattern carries one."""

    carrying = {
        (module, name, pattern)
        for module, exports in SCHEMAS.items()
        for name, model in exports
        for pattern in patterns_of(for_ajv(model.model_json_schema()))
        if WHITESPACE_ESCAPE.search(pattern)
    }

    assert carrying == set()

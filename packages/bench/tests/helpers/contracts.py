"""What the contracts' test modules share: the hand-written example records' folder, the pinned survey's folder, one drafting record the contract accepts, a key's place as the readers say it, and every contract model with its module.

Beside them, a refusal's places and kinds in the validator's order.
"""

from collections.abc import Iterable
from types import ModuleType
from typing import Any

from pydantic import BaseModel

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.testing import contracts_modules
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data"


# A drafting record the contract accepts, used as it is by test_contracts_records.py and varied in one place by test_tier_holds.py.
DRAFTING: dict[str, Any] = {
    "drafters": [{"id": "m", "reasoning": "low", "endpoint": "example"}],
    "scorers": ["s"],
    "embedder": "e",
    "thresholds": {"score": 0.5, "similarity": 0.5},
}


# A continuation spec the contract accepts: every style's prompt by product, version and sha256, and the reviewer prompt's sha256.
PROMPT = {"product": "Example Harness", "version": "1.2.3", "sha256": "a" * 64}


CONTINUATIONS: dict[str, Any] = {
    "prompts": {
        "claude-code": PROMPT,
        "codex": PROMPT,
        "antigravity": PROMPT,
        "opencode": PROMPT,
    },
    "reviewer_prompt_sha256": "b" * 64,
}


# A tier.yaml the contract accepts, before any draft.
TIER_FILE: dict[str, Any] = {
    "seed": 1,
    "tokenizer": "words",
    "tool_output_truncation": {
        "name": "head_tail",
        "version": 2,
        "threshold": 20000,
        "head": 10000,
        "tail": 10000,
    },
    "drafted_truncation": {
        "name": "head_tail",
        "version": 2,
        "threshold": 20000,
        "head": 10000,
        "tail": 10000,
    },
    "calibration_sha256": None,
    "embedder": None,
    "near_duplicate": None,
}


# Two pillars' splits as tier.yaml records them, hand-written: coding in one level, research by domain first, the counts summing to each target and a research source's count the sum of its counts over the domains.
CODING_SHARES: dict[str, Any] = {
    "pillar": "coding",
    "target": 7,
    "sources": {
        "example-swe": {"weight": 2.0, "chosen": 4},
        "example-cli": {"weight": 1.0, "chosen": 3},
    },
}


RESEARCH_SHARES: dict[str, Any] = {
    "pillar": "research",
    "target": 5,
    "sources": {
        "example-lab": {"weight": 2.0, "chosen": 3},
        "example-notes": {"weight": 0.5, "chosen": 2},
    },
    "domains": {
        "ml": {"weight": 1.0, "chosen": {"example-lab": 2}},
        "cs": {"weight": 1.0, "chosen": {"example-lab": 1, "example-notes": 1}},
        "physics": {"weight": 1.0, "chosen": {"example-notes": 1}},
        "chemistry": {"weight": 1.0, "chosen": {}},
        "biology": {"weight": 1.0, "chosen": {}},
    },
}


FACTS: dict[str, Any] = {
    "seed": 1,
    "tokenizer": "words",
    "tool_output_truncation": TIER_FILE["tool_output_truncation"],
    "drafted_truncation": TIER_FILE["tool_output_truncation"],
}


SELECTION: dict[str, Any] = {
    "algorithm": "farthest_first",
    "cap": 0.5,
    "shares": [CODING_SHARES, RESEARCH_SHARES],
    "queues": "7" * 64,
}


SURVEY = DATA / "survey" / "example-issues"


def refusals(refused: RefusalError) -> list[tuple[tuple[str | int, ...], str]]:
    """The places and kinds of the refusal's errors, in the validator's order."""

    assert refused.error is not None

    return [(error["loc"], error["type"]) for error in refused.error.errors()]


def place_among(
    keys: Iterable[str], key: str, word: str = "key", *, before: str | None = None
) -> str:
    """A key's place as the readers say it, `key i of n`, counted from one over `keys`: a mapping's keys as written, or a contract model's fields with `word` "field"; a key outside `keys` lands last, where a planted key lands.

    A key `before` names puts the outside key before it instead, where an inserted line lands.
    A test derives every place this way and pins no number, so a field added to a record model
    moves no place assertion; the byte comparisons of a writer's output, the record as written,
    move with it by design.
    """

    named = list(keys)
    if key not in named:
        named.insert(len(named) if before is None else named.index(before), key)

    return f"{word} {named.index(key) + 1} of {len(named)}"


def contract_models() -> list[tuple[ModuleType, type[BaseModel]]]:
    """Every model a module of thirdviewbench.contracts declares, with its module, through the renderer's own discovery, which walks the packages below it; a parametrized RootModel[...] pydantic makes on the way is none."""

    found = []
    for module in contracts_modules():
        found.extend(
            (module, value)
            for name, value in vars(module).items()
            if isinstance(value, type)
            and issubclass(value, BaseModel)
            and value.__module__ == module.__name__
            and "[" not in name
        )

    return found

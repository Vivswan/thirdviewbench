"""The writer compares and copies a record's tier facts by the Hold each field of TierFacts carries, so a fact added tomorrow is held by construction or stops the contract at import.

The three fact sets were once hand-kept in tier_file_agrees and tier_file_of beside the contract,
where a fourth fact would have passed both unheld.
"""

from typing import Annotated

import pytest
from helpers.contracts import DRAFTING, FACTS, SELECTION, TIER_FILE
from pydantic import ConfigDict, Field

from thirdviewbench.contracts.build import (
    HELD_FACTS,
    Hold,
    TierFacts,
    facts_held,
    held_facts,
)
from thirdviewbench.contracts.refusal import Contract
from thirdviewbench.contracts.store import TierFile
from thirdviewbench.data.build.build.holds import tier_file_agrees
from thirdviewbench.data.build.build.landing import tier_file_of

# The hand-written tier file under the facts' tokenizer, which the facts agree with.
AGREED = {**TIER_FILE, "tokenizer": FACTS["tokenizer"]}

# Per fact held once said, a value tier.yaml or an input may say, and another one.
SAID: dict[str, tuple[object, object]] = {
    "splits": ({"dev": ["a" * 64]}, {"test": ["a" * 64]}),
    "drafting": (DRAFTING, {**DRAFTING, "scorers": ["s", "other"]}),
    "selection": (SELECTION, {**SELECTION, "cap": 0.25}),
    "queues_sha256": ("7" * 64, "8" * 64),
}

# Per fact held always, a value other than FACTS'.
OTHER: dict[str, object] = {
    "seed": 2,
    "tokenizer": "o200k_base",
    "drafted_truncation": {
        **FACTS["drafted_truncation"],
        "threshold": 19000,
        "head": 9000,
    },
}


class Unheld(Contract):
    """A facts record whose field carries no hold: the read's negative control."""

    model_config = ConfigDict(extra="forbid")

    seed: Annotated[int, Hold.ALWAYS] = Field(description="A fact with its hold.")
    later: int = Field(description="A fact with no hold.")


class Twice(Contract):
    """A facts record whose field carries two holds: the read's other negative control."""

    model_config = ConfigDict(extra="forbid")

    seed: Annotated[int, Hold.ALWAYS, Hold.BY_TIER] = Field(
        description="A fact with two holds."
    )


def facts_saying(name: str, value: object) -> TierFacts:
    """FACTS with the one fact saying the value."""

    return TierFacts.model_validate({**FACTS, name: value})


def test_every_fact_carries_one_hold_and_the_read_refuses_the_rest() -> None:
    """What would drift silently: a field added to TierFacts without a hold would reach neither tier_file_agrees nor tier_file_of.

    The read at import gives every fact one hold, the three holds partition
    them, and a facts record whose field has no hold or two is refused by the field's name.
    """

    assert set(HELD_FACTS) == set(TierFacts.model_fields)
    assert sorted(name for hold in Hold for name in facts_held(hold)) == sorted(
        HELD_FACTS
    )
    assert set(facts_held(Hold.ONCE_SAID)) == set(SAID)
    assert set(facts_held(Hold.ALWAYS)) == set(OTHER)
    assert facts_held(Hold.BY_TIER) == ("tool_output_truncation",)

    with pytest.raises(TypeError, match=r"^Unheld\.later: 0 holds, one is the rule$"):
        held_facts(Unheld)

    with pytest.raises(TypeError, match=r"^Twice\.seed: 2 holds, one is the rule$"):
        held_facts(Twice)


@pytest.mark.parametrize("name", sorted(OTHER))
def test_a_fact_held_always_refuses_another_value(name: str) -> None:
    """A fact held always is compared on every build: the facts agree with tier.yaml as hand-written, and another value of the one fact is refused."""

    facts = TierFacts.model_validate(FACTS)
    otherwise = facts_saying(name, OTHER[name])
    declared = TierFile.model_validate(AGREED)

    assert tier_file_agrees(declared, facts)
    assert not tier_file_agrees(declared, otherwise)


@pytest.mark.parametrize("name", sorted(SAID))
def test_a_fact_held_once_said_is_kept_or_repeated(name: str) -> None:
    """A tier.yaml saying nothing of a fact agrees with every input and takes the input's value; one saying a value holds the input to it.

    The file keeps the value where the input says nothing, repeats it where the input says the
    same, and refuses another value.
    """

    value, other = SAID[name]
    silent = TierFacts.model_validate(FACTS)
    saying = facts_saying(name, value)
    otherwise = facts_saying(name, other)
    unsaid = TierFile.model_validate(AGREED)

    assert [
        tier_file_agrees(unsaid, facts) for facts in (silent, saying, otherwise)
    ] == [
        True,
        True,
        True,
    ]

    said = TierFile.model_validate({**AGREED, name: value})
    kept = tier_file_of(silent, said, said.tool_output_truncation)

    assert [tier_file_agrees(said, facts) for facts in (silent, saying, otherwise)] == [
        True,
        True,
        False,
    ]
    assert getattr(kept, name) == getattr(saying, name)
    taken = tier_file_of(saying, unsaid, said.tool_output_truncation)
    assert getattr(taken, name) == getattr(saying, name)


@pytest.mark.parametrize(
    ("model", "document"),
    [(TierFacts, FACTS), (TierFile, AGREED)],
    ids=["facts", "file"],
)
def test_a_drafted_cut_roomier_than_the_stored_cut_is_refused_on_the_facts_and_the_file(
    model: type[Contract], document: dict[str, object]
) -> None:
    """A run recuts the stored form to the drafted cut and restores nothing, so a drafted cut keeping more than the stored one on any side is refused at the field, while the equal cut and a tighter one are taken."""

    stored = document["tool_output_truncation"]
    assert isinstance(stored, dict)
    tighter = {
        **stored,
        "threshold": stored["threshold"] - 1,
        "head": stored["head"] - 1,
    }

    assert model.model_validate({**document, "drafted_truncation": stored})
    assert model.model_validate({**document, "drafted_truncation": tighter})
    # Each roomier cut is a cut on its own: the other side gives what the widened side takes.
    roomier_by_side = [
        {**stored, "threshold": stored["threshold"] + 1},
        {**stored, "head": stored["head"] + 1, "tail": stored["tail"] - 1},
        {**stored, "head": stored["head"] - 1, "tail": stored["tail"] + 1},
    ]
    for roomier in roomier_by_side:
        with pytest.raises(ValueError, match="drafted_truncation") as refused:
            model.model_validate({**document, "drafted_truncation": roomier})
        assert "keeps more than the stored cut on a side" in str(refused.value)

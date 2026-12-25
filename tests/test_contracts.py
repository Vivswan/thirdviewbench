"""The contracts against their hand-written example records."""

import json
from pathlib import Path

from thirdviewbench.contracts.sessions import Turn

TURNS = Path(__file__).parent / "fixtures" / "sessions" / "turns.jsonl"


def test_example_turns_still_parse_as_turn() -> None:
    """The fixture and the model drift apart silently: every example record must still round-trip through Turn."""

    records = [
        json.loads(line) for line in TURNS.read_text(encoding="utf-8").splitlines()
    ]

    assert [Turn.model_validate(record).model_dump() for record in records] == records

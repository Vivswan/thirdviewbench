"""The loop contract against a loop short of a find run on a scored split.

A loop whose split listed no run under the find call was read as whole and fell over inside the
replay, a KeyError on the missing view or an IndexError on the empty list; the contract refuses
both shapes when the record is read, by the split's place and the kind the trade-off names.
"""

import pytest
from helpers.contracts import place_among
from helpers.tune import loop_stub, truths_of

from thirdviewbench.contracts.refusal import RefusalError, RuleError
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.words import TuneReason


@pytest.mark.parametrize(
    "val_runs",
    [{}, {"find": []}],
    ids=["no view under the split", "an empty find list"],
)
def test_a_loop_whose_scored_split_lists_no_find_run_is_refused_by_place_and_kind(
    val_runs: dict[str, list],
) -> None:
    """Both shapes are refused at the record, at the split's place with the kind the trade-off's rule names, before any command reads a run; the whole loop reads back first, so the refusal is the patched split's alone."""

    document = loop_stub(truths_of(8)).model_dump(mode="json")
    Loop.model_validate(document)

    document["runs"]["val"] = val_runs

    with pytest.raises(RefusalError) as refused:
        Loop.model_validate(document)

    error = refused.value.error.errors()[0]["ctx"]["error"]
    assert isinstance(error, RuleError)
    assert (error.place, error.reason) == (("runs", "val"), TuneReason.NO_FIND_RUN)
    assert (
        str(refused.value)
        == f"runs {place_among(document['runs'], 'val')}: lists no find run"
    )

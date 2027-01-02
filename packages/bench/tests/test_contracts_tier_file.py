"""The tier file's contracts and the profile's.

A profile round-trips with its optional fields left out, tier.yaml pins a continuation spec whole
or not at all and records its selection once, the shares cover every pillar once, and a repeated
line is named by its positions, never its text.

The example records are test_contracts_records.py's and the survey's contracts test_contracts_survey.py's.
"""

from typing import get_args

import pytest
from helpers.contracts import (
    CODING_SHARES,
    CONTINUATIONS,
    FACTS,
    RESEARCH_SHARES,
    SELECTION,
    TIER_FILE,
    place_among,
)
from pydantic import BaseModel

from thirdviewbench.contracts.build import TierFacts
from thirdviewbench.contracts.refusal import RefusalError, RuleError
from thirdviewbench.contracts.root import (
    STYLES,
    OneLevelPillar,
    Pillar,
    PillarShares,
    Profile,
    ReaderBase,
    ResearchShares,
    Selection,
)
from thirdviewbench.contracts.store import TierFile
from thirdviewbench.readers.strict_yaml import refusal, validated

# A profile the contract accepts, which each refusal case below changes in one place.
PROFILE = {"reader": "a reader", "conditions": ["alpha"], "rule": "Short.\nMore."}


def test_a_tier_files_continuation_spec_names_every_style_once_or_is_left_out() -> None:
    """tier.yaml pins a compaction prompt per style, all four, and the reviewer prompt.

    One style missing and one outside the closed set are refused at their place by kind, and a
    tier.yaml without the key dumps without it, so the hash and a rewrite see the file as written.

    What would drift silently: root check reads a continuation row's prompt_sha256 against the
    tier.yaml's entry for the row's style, and a tier.yaml that lacked a style would hold no entry
    to read.
    """

    with_spec = {**TIER_FILE, "continuations": CONTINUATIONS}
    assert TierFile.model_validate(with_spec).model_dump() == with_spec
    assert TierFile.model_validate(TIER_FILE).model_dump() == TIER_FILE

    three = {style: CONTINUATIONS["prompts"][style] for style in STYLES[:3]}
    with pytest.raises(RefusalError) as missing:
        TierFile.model_validate(
            {**TIER_FILE, "continuations": {**CONTINUATIONS, "prompts": three}}
        )
    assert "continuations.prompts: Dictionary should have at least 4 items" in str(
        missing.value
    )

    five = {**CONTINUATIONS["prompts"], "gemini-cli": CONTINUATIONS["prompts"]["codex"]}
    with pytest.raises(RefusalError) as foreign:
        TierFile.model_validate(
            {**TIER_FILE, "continuations": {**CONTINUATIONS, "prompts": five}}
        )
    assert (
        str(foreign.value)
        == f"continuations.prompts {place_among(five, 'gemini-cli')}, [key]: Input should be 'claude-code', 'codex', 'antigravity' or 'opencode'"
    )

    prompts = TierFile.model_json_schema()["$defs"]["ContinuationSpec"]["properties"][
        "prompts"
    ]
    assert prompts["propertyNames"] == {"enum": list(STYLES)}
    assert prompts["minProperties"] == len(STYLES)


@pytest.mark.parametrize(
    ("model", "record"),
    [
        (Profile, PROFILE),
        (Profile, {**PROFILE, "conditions": [], "check": ["a"], "sources": ["s"]}),
        (ReaderBase, {}),
        (ReaderBase, {"conditions": ["alpha", "beta"], "check": ["a", "b"]}),
        (Profile, {**PROFILE, "conditions": ["easy-read", "slow-reader"]}),
    ],
    ids=[
        "the three required fields",
        "a general reader with both optional lists",
        "an empty base",
        "a base of two fields",
        "two hyphenated words in alphabetical order",
    ],
)
def test_a_profile_shape_round_trips_with_its_optional_fields_left_out(
    model: type[BaseModel], record: dict[str, object]
) -> None:
    """A field left out of a file stays out of its dump, so the hash and a rewrite see the file as written, never a null key the contract refuses.

    The two shapes are the base and the resolved profile, a file as written being validated only as what it
    resolves to.
    """

    assert model.model_validate(record).model_dump() == record


@pytest.mark.parametrize(
    ("model", "change", "where", "message"),
    [
        (
            Profile,
            {"reader": ""},
            ("reader",),
            "String should have at least 1 character",
        ),
        (Profile, {"reader": "  "}, ("reader",), "Value error, is blank"),
        (
            Profile,
            {"reader": "two\nlines"},
            ("reader",),
            "Value error, holds a line break, one line is wanted",
        ),
        (
            Profile,
            {"reader": "a\rb"},
            ("reader",),
            "Value error, holds a line break, one line is wanted",
        ),
        (
            Profile,
            {"reader": "a\u2028b"},
            ("reader",),
            "Value error, holds a line break, one line is wanted",
        ),
        (
            Profile,
            {"reader": "a reader\n"},
            ("reader",),
            "Value error, holds a line break, one line is wanted",
        ),
        (Profile, {"rule": ""}, ("rule",), "String should have at least 1 character"),
        (
            Profile,
            {"rule": " \nSecond line says it."},
            ("rule",),
            "Value error, line one, the short form, is blank",
        ),
        (
            Profile,
            {"rule": " \r\nSecond line says it."},
            ("rule",),
            "Value error, line one, the short form, is blank",
        ),
        (
            Profile,
            {"rule": "\u2028Second line says it."},
            ("rule",),
            "Value error, line one, the short form, is blank",
        ),
        (
            Profile,
            {"conditions": ["Easy Read"]},
            ("conditions", 0),
            "String should match pattern '^[a-z]+(?:-[a-z]+)*$'",
        ),
        (
            Profile,
            {"conditions": ["a" * 33]},
            ("conditions", 0),
            "String should have at most 32 characters",
        ),
        (
            Profile,
            {"conditions": ["beta", "beta"]},
            ("conditions",),
            "Value error, must list each condition once, in alphabetical order",
        ),
        (
            Profile,
            {"conditions": ["beta", "alpha"]},
            ("conditions",),
            "Value error, must list each condition once, in alphabetical order",
        ),
        (
            Profile,
            {"conditions": "alpha"},
            ("conditions",),
            "Input should be a valid list",
        ),
        (
            Profile,
            {"conditions": None},
            ("conditions",),
            "Value error, is null: give it a value, or leave the key out to take the base's",
        ),
        (
            Profile,
            {"check": []},
            ("check",),
            "List should have at least 1 item after validation, not 0",
        ),
        (
            Profile,
            {"check": ["a", "a"]},
            ("check",),
            "Value error, gives entry 1 again as entry 2",
        ),
        (
            Profile,
            {"check": ["a\nb"]},
            ("check", 0),
            "Value error, holds a line break, one line is wanted",
        ),
        (
            Profile,
            {"check": None},
            ("check",),
            "Value error, is null: leave the key out",
        ),
        (
            Profile,
            {"sources": []},
            ("sources",),
            "List should have at least 1 item after validation, not 0",
        ),
        (
            Profile,
            {"sources": [""]},
            ("sources", 0),
            "String should have at least 1 character",
        ),
        (
            Profile,
            {"sources": ["s", "s"]},
            ("sources",),
            "Value error, gives entry 1 again as entry 2",
        ),
        (Profile, {"note": "x"}, ("note",), "Extra inputs are not permitted"),
        (Profile, {"reader": 7}, ("reader",), "Input should be a valid string"),
        (Profile, {"check": False}, ("check",), "Input should be a valid list"),
        (Profile, {"conditions": 1}, ("conditions",), "Input should be a valid list"),
        (
            Profile,
            {"check": ["x", b"x"]},
            ("check", 1),
            "Input should be a valid string",
        ),
        (
            Profile,
            {"sources": ["s", b"s"]},
            ("sources", 1),
            "Input should be a valid string",
        ),
        (ReaderBase, {"rule": "x"}, ("rule",), "Extra inputs are not permitted"),
        (
            ReaderBase,
            {"sources": ["s"]},
            ("sources",),
            "Extra inputs are not permitted",
        ),
        (
            ReaderBase,
            {"reader": None},
            ("reader",),
            "Value error, is null: leave the key out",
        ),
        (
            ReaderBase,
            {"check": ["a", "a"]},
            ("check",),
            "Value error, gives entry 1 again as entry 2",
        ),
        (
            Profile,
            {"rule": None},
            ("rule",),
            "Value error, is null: give it a value",
        ),
        (
            ReaderBase,
            {"conditions": ["gamma", "gamma"]},
            ("conditions",),
            "Value error, must list each condition once, in alphabetical order",
        ),
    ],
    ids=[
        "an empty reader",
        "a blank reader",
        "a reader of two lines",
        "a reader with a carriage return",
        "a reader with a line separator",
        "a reader ending in a line break",
        "an empty rule",
        "a rule whose line one is blank",
        "a rule whose line one is blank under CRLF",
        "a rule opening with a line separator",
        "a condition with a capital and a space",
        "a condition of 33 characters",
        "a condition twice",
        "conditions out of alphabetical order",
        "conditions as one string",
        "conditions as null",
        "an empty check list",
        "a check line twice",
        "a check line of two lines",
        "check as null",
        "an empty sources list",
        "an empty source line",
        "a source line twice",
        "an extra key",
        "a reader that is a number",
        "a check that is a boolean, once a TypeError",
        "conditions that are a number, once a TypeError",
        "a binary check item, which lax reading would fold into a repeat",
        "a binary source item",
        "a base with a rule",
        "a base with sources",
        "a base with a null reader",
        "a base with a check line twice",
        "a null rule",
        "a base with a condition twice",
    ],
)
def test_the_profile_shapes_refuse_at_construction(
    model: type[BaseModel],
    change: dict[str, object],
    where: tuple[object, ...],
    message: str,
) -> None:
    """A profile outside its shape cannot be built, so no hash and no run meets one.

    Outside it: a reader blank or holding any line break of str.splitlines's set, a rule whose short form is
    blank, conditions malformed, repeated or out of alphabetical order, a check or source list empty, a
    line blank or repeated, a key given as null, a base holding a rule or sources.
    """

    record = PROFILE if model is Profile else {}

    with pytest.raises(RefusalError) as refusal:
        model.model_validate({**record, **change})

    refused = refusal.value.error
    assert refused is not None
    first = refused.errors()[0]
    assert (first["loc"], first["msg"]) == (where, message)


def test_a_tier_file_records_its_selection_once_and_no_key_when_no_queue_chose_the_counts() -> (
    None
):
    """The ordering, the cap, the weights used and the counts chosen are read back from tier.yaml as the selection recorded them, the research pillar's by domain, and a tier.yaml built by no queue, the personal tier's, writes no selection key.

    What would drift silently: a tier.yaml that says nothing of why a source holds the count
    it does, or one that carries an empty record every reader must skip.
    """

    declared = TierFile.model_validate({**TIER_FILE, "selection": SELECTION})

    assert declared.selection is not None
    assert declared.selection.algorithm == "farthest_first"
    assert [share.pillar for share in declared.selection.shares] == [
        "coding",
        "research",
    ]
    research = declared.selection.shares[1]
    assert isinstance(research, ResearchShares)
    assert research.domains["cs"].chosen == {"example-lab": 1, "example-notes": 1}
    assert research.sources["example-notes"].weight == 0.5
    assert declared.model_dump()["selection"] == SELECTION
    assert "selection" not in TierFile.model_validate(TIER_FILE).model_dump()
    assert "selection" not in TierFacts.model_validate(FACTS).model_dump()
    assert (
        TierFacts.model_validate({**FACTS, "selection": SELECTION}).model_dump()[
            "selection"
        ]
        == SELECTION
    )


def test_a_tier_file_names_one_queues_artifact_across_its_fact_and_its_selection() -> (
    None
):
    """The queues fact, which the first input that says it brings, and the selection's digest, which the selection step brings, name one artifact: equal digests pass, either alone passes, and two apart are refused at the selection's queues.

    What would drift silently: a tier.yaml built from two individually valid inputs carrying two
    artifacts' digests under a description that says they name one.
    """

    digest = SELECTION["queues"]
    agreeing = TierFile.model_validate(
        {**TIER_FILE, "queues_sha256": digest, "selection": SELECTION}
    )
    fact_alone = TierFile.model_validate({**TIER_FILE, "queues_sha256": digest})
    selection_alone = TierFile.model_validate({**TIER_FILE, "selection": SELECTION})

    assert agreeing.selection is not None and selection_alone.selection is not None
    assert (agreeing.queues_sha256, agreeing.selection.queues) == (digest, digest)
    assert (fact_alone.queues_sha256, fact_alone.selection) == (digest, None)
    assert (selection_alone.queues_sha256, selection_alone.selection.queues) == (
        None,
        digest,
    )
    with pytest.raises(RefusalError) as refusal:
        TierFile.model_validate(
            {**TIER_FILE, "queues_sha256": "8" * 64, "selection": SELECTION}
        )

    # A rule of tier.yaml itself: pydantic's location is the record's, the renderer says the place.
    refused = refusal.value.error
    assert refused is not None
    first = refused.errors()[0]
    assert (first["loc"], first["msg"]) == (
        (),
        "Value error, names another queues artifact than the tier's queues_sha256",
    )


@pytest.mark.parametrize(
    ("record", "document", "where", "message"),
    [
        (
            ResearchShares,
            {**RESEARCH_SHARES, "target": 4},
            ("sources",),
            "Value error, chooses more than the target",
        ),
        (
            ResearchShares,
            {
                **RESEARCH_SHARES,
                "domains": {
                    k: v
                    for k, v in RESEARCH_SHARES["domains"].items()
                    if k != "biology"
                },
            },
            ("domains",),
            "Value error, gives some of the five domains no share",
        ),
        (
            ResearchShares,
            {
                **RESEARCH_SHARES,
                "domains": {
                    **RESEARCH_SHARES["domains"],
                    "ml": {
                        "weight": 1.0,
                        "chosen": {"example-lab": 2, "example-other": 1},
                    },
                },
            },
            ("domains", "ml", "chosen", "example-other"),
            "Value error, names a source the split lacks",
        ),
        (
            ResearchShares,
            {
                **RESEARCH_SHARES,
                "domains": {
                    **RESEARCH_SHARES["domains"],
                    "ml": {"weight": 1.0, "chosen": {"example-lab": 1}},
                },
            },
            ("sources", "example-lab", "chosen"),
            "Value error, is not the sum of the source's counts over the domains",
        ),
        (
            ResearchShares,
            {k: v for k, v in RESEARCH_SHARES.items() if k != "domains"},
            ("domains",),
            "Field required",
        ),
        (
            PillarShares,
            {**CODING_SHARES, "domains": {}},
            ("domains",),
            "Extra inputs are not permitted",
        ),
        (
            PillarShares,
            {
                **CODING_SHARES,
                "sources": {"example-swe": {"weight": 0, "chosen": 4}},
            },
            ("sources", "example-swe", "weight"),
            "Input should be greater than 0",
        ),
        (
            TierFile,
            {
                **TIER_FILE,
                "selection": {**SELECTION, "shares": [CODING_SHARES, CODING_SHARES]},
            },
            ("shares", 1),
            "Value error, names a pillar again",
        ),
        (
            Selection,
            {**SELECTION, "shares": [RESEARCH_SHARES, CODING_SHARES, RESEARCH_SHARES]},
            ("shares", 2),
            "Value error, names a pillar again",
        ),
        (
            Selection,
            {**SELECTION, "algorithm": "nearest_first"},
            ("algorithm",),
            "Input should be 'farthest_first'",
        ),
    ],
    ids=[
        "counts past the target",
        "a domain without its share",
        "a domain naming a source the split lacks",
        "a source's count that is not its sum over the domains",
        "a research split without its domains",
        "a one-level split with domains",
        "a weight of zero",
        "a pillar split twice in a tier.yaml",
        "a pillar split twice in a selection",
        "an ordering outside the closed set",
    ],
)
def test_the_shares_contract_refuses_a_split_no_tier_was_built_from(
    record: type[BaseModel],
    document: dict[str, object],
    where: tuple[object, ...],
    message: str,
) -> None:
    """A recorded split the function could not have produced is refused by place and kind, never a source's name.

    The counts within the target, every domain shared, each domain's sources among the split's
    and summing to the source's count, the pillar told apart by its key, a weight positive, a
    pillar once per selection, and the ordering one of the closed set. A rule's place is the
    RuleError's own, a mapping's key among it, which the renderer says by position among the
    keys; pydantic's loc names the field its own checks refuse.
    """

    with pytest.raises(RefusalError) as refusal:
        record.model_validate(document)

    refused = refusal.value.error
    assert refused is not None
    first = refused.errors()[0]
    error = first.get("ctx", {}).get("error")
    place = error.place if isinstance(error, RuleError) else first["loc"]
    assert (place, first["msg"]) == (where, message)


@pytest.mark.parametrize(
    ("change", "rendered"),
    [
        (
            {"ml": {"weight": 1.0, "chosen": {"example-lab": 2, "example-other": 1}}},
            f"domains {place_among(RESEARCH_SHARES['domains'], 'ml')}, chosen key 2 of 2: names a source the split lacks",
        ),
        (
            {"ml": {"weight": 1.0, "chosen": {"example-lab": 1}}},
            f"sources {place_among(RESEARCH_SHARES['sources'], 'example-lab')}, chosen: is not the sum of the source's counts over the domains",
        ),
        (
            {"physics": {"weight": 1.0, "chosen": {}}},
            f"sources {place_among(RESEARCH_SHARES['sources'], 'example-notes')}, chosen: is not the sum of the source's counts over the domains",
        ),
    ],
    ids=[
        "a source the split lacks",
        "the first source's sum",
        "the second source's sum",
    ],
)
def test_a_research_split_refusal_renders_its_source_by_position_never_by_name(
    change: dict[str, object], rendered: str
) -> None:
    """Through validated(), the renderer says a refused source by its place among the mapping's keys, so the line carries no source name: the key in the RuleError's place is read, never printed."""

    document = {
        **RESEARCH_SHARES,
        "domains": {**RESEARCH_SHARES["domains"], **change},
    }

    with pytest.raises(RefusalError) as refused:
        validated(document, ResearchShares)

    assert refusal(refused.value) == rendered
    assert "example-" not in refusal(refused.value)


def test_the_two_shares_records_cover_every_pillar_once() -> None:
    """A new pillar drifts silently past PillarShares' literal without this pin: the one-level pillars and research together are Pillar's members, each once, so Selection.shares can carry every pillar the registry can declare."""

    one_level = set(get_args(OneLevelPillar))
    research = set(get_args(ResearchShares.model_fields["pillar"].annotation))

    assert get_args(PillarShares.model_fields["pillar"].annotation) == get_args(
        OneLevelPillar
    )
    assert research == {"research"}
    assert one_level & research == set()
    assert one_level | research == set(get_args(Pillar))


def test_a_repeated_check_line_is_named_by_its_positions_never_by_its_text() -> None:
    """A stored file's text never appears in a message, so a repeated criterion is refused by the two positions it holds, and the planted text is absent from every line the refusal prints."""

    planted = "could this reader take the answer from the first screen"

    with pytest.raises(RefusalError) as refusal:
        validated({**PROFILE, "check": [planted, "is it short", planted]}, Profile)

    lines = refusal.value.problems()
    assert lines == ["check: gives entry 1 again as entry 3"]
    assert all(planted not in line for line in lines)


def test_every_fields_problem_is_reported_together_in_field_order() -> None:
    """The command prints each problem a file has, so the contract reports a blank reader beside the missing conditions and rule, and three null keys as three problems at their fields, in field order whatever the process.

    Each null's advice is the one that applies: a required field takes a value, one a base may supply may be
    left out, an optional one is left out.
    """

    with pytest.raises(RefusalError) as blank:
        validated({"reader": ""}, Profile)

    with pytest.raises(RefusalError) as nulls:
        validated({"reader": None, "conditions": None, "rule": None}, Profile)

    assert blank.value.problems() == [
        "reader: String should have at least 1 character",
        "conditions: Field required",
        "rule: Field required",
    ]
    assert nulls.value.problems() == [
        "reader: is null: give it a value, or leave the key out to take the base's",
        "conditions: is null: give it a value, or leave the key out to take the base's",
        "rule: is null: give it a value",
    ]


def test_a_malformed_item_never_hides_a_repeat_in_the_same_field() -> None:
    """A blank check line between two copies of another reported the blank alone, the repeat only on the next run: the items and the repeats are judged together, each item's problem at its place and the repeats' as one more line."""

    with pytest.raises(RefusalError) as refusal:
        validated({**PROFILE, "check": ["short", "", "short"]}, Profile)

    assert refusal.value.problems() == [
        "check.1: String should have at least 1 character",
        "check: gives entry 1 again as entry 3",
    ]


@pytest.mark.parametrize(
    "conditions",
    [["beta", "Bad", "beta"], ["beta", "Bad", "alpha"]],
    ids=[
        "a malformed word beside a repeat",
        "a malformed word beside a wrong order",
    ],
)
def test_a_malformed_word_never_hides_the_repeat_or_the_order(
    conditions: list[str],
) -> None:
    """A malformed word reported alone, the repeat or the wrong order only on the next run: the malformed item and the once-and-sorted rule over the well-formed ones come together in one refusal."""

    with pytest.raises(RefusalError) as refusal:
        validated({**PROFILE, "conditions": conditions}, Profile)

    assert refusal.value.problems() == [
        "conditions.1: String should match pattern '^[a-z]+(?:-[a-z]+)*$'",
        "conditions: must list each condition once, in alphabetical order",
    ]


@pytest.mark.parametrize(
    ("field", "items", "lines"),
    [
        (
            "check",
            ["a", 4, "a"],
            [
                "check.1: Input should be a valid string",
                "check: gives entry 1 again as entry 3",
            ],
        ),
        (
            "check",
            [7, "a", "a"],
            [
                "check.0: Input should be a valid string",
                "check: gives entry 2 again as entry 3",
            ],
        ),
        (
            "sources",
            ["s", None, "s"],
            [
                "sources.1: Input should be a valid string",
                "sources: gives entry 1 again as entry 3",
            ],
        ),
    ],
    ids=[
        "a number before a repeat",
        "a number first",
        "a null before a repeated source",
    ],
)
def test_a_repeat_keeps_its_given_place_past_an_item_that_is_no_string(
    field: str, items: list[object], lines: list[str]
) -> None:
    """A list filtered of its non-strings before the repeat check named entry 2 where the file's repeat was entry 3: the verdict reads the list as given, skipping an item that is no string but counting its place."""

    with pytest.raises(RefusalError) as refusal:
        validated({**PROFILE, field: items}, Profile)

    assert refusal.value.problems() == lines


def test_every_repeat_of_a_list_is_said_by_its_positions_beside_a_malformed_item() -> (
    None
):
    """A list with two entries given again and an item that is no string reported the first repeat alone: every repeat is one line by its two positions, beside the item's own problem at its place."""

    with pytest.raises(RefusalError) as refusal:
        validated({**PROFILE, "check": ["a", "a", "b", "b", 2]}, Profile)

    assert refusal.value.problems() == [
        "check.4: Input should be a valid string",
        "check: gives entry 1 again as entry 2",
        "check: gives entry 3 again as entry 4",
    ]

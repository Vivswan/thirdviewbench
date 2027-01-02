"""The survey's contracts: a run's figures ride to its summary, a token count that is negative or does not add up is refused at its field, a companion's field prep round-trips, and a research run's domain is refused by place and kind, never the value.

The example records are test_contracts_records.py's and the tier file's contracts
test_contracts_tier_file.py's.
"""

import json
import math
import traceback
from dataclasses import replace
from typing import get_args

import pytest
from helpers.contracts import SURVEY, place_among
from pydantic import BaseModel

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import DOMAINS, AgenticPillar, Domain, is_blank
from thirdviewbench.contracts.survey.companion import FieldFromRepository
from thirdviewbench.contracts.survey.declared import Declared
from thirdviewbench.contracts.survey.run import (
    DOMAIN_OUTSIDE_FIVE,
    NO_DOMAIN_FIELD,
    PER_RUN,
    DomainDeclaration,
    Run,
    declared_absent,
    domain_order,
)
from thirdviewbench.contracts.survey.shortlist import DomainCounts, Shortlist
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.sources.records import (
    DOMAIN_AGAINST_NO_FIELD,
    DOMAIN_MISSING,
    DOMAIN_OUTSIDE_TABLE,
    PILLAR_AGAINST_SOURCE,
    Reader,
    RowShapeError,
    agentic_source,
    declared,
    declared_on,
    domain_of,
    domained,
    outside_the_five,
)
from thirdviewbench.data.survey.sources.records import Source as SourceHandle
from thirdviewbench.readers.strict_yaml import validated

# A chat run of no turns, the fewest fields a Run takes, so a figures case varies the one key alone.
RUN = {
    "source": "example-chats",
    "source_id": "chat-0001",
    "pillar": "chat",
    "session_model": None,
    "repository": None,
    "task": "a question",
    "task_kind": "chat",
    "language": "en",
    "verifiable": False,
    "resolved": None,
    "ended": True,
    "end_kind": "final_report",
    "messages": [],
}


# The first summary line of the example issues' pin as written, from before the domain field, and parsed.
SUMMARY_TEXT = (SURVEY / "summaries.jsonl").read_text(encoding="utf-8").splitlines()[0]


SUMMARY_LINE: dict[str, object] = json.loads(SUMMARY_TEXT)


# The survey's own figures on the pinned line: the rank block's three token counts, as every summary carries them.
SURVEY_FIGURES: dict[str, float] = dict(SUMMARY_LINE["figures"])


# The hand-written record of each model a figure rides on.
BASE_RECORD = {Run: RUN, RunSummary: SUMMARY_LINE}


# A summary's token counts moved off one another, each refused at its rule: the identity the two sums and the largest output hold, and the figures' copy of them.
MISMATCHED_COUNTS = [
    pytest.param(
        {"tool_output_tokens": 1},
        "conversation_tokens and tool_output_tokens sum to 62, not tokens 71",
        id="the split off the total",
    ),
    pytest.param(
        {"largest_tool_output_tokens": 11},
        "largest_tool_output_tokens 11 exceeds tool_output_tokens 10",
        id="the largest output over the sum",
    ),
    pytest.param(
        {"conversation_tokens": 64, "tool_output_tokens": 7},
        "figures lacks the rank's conversation_tokens",
        id="the figures behind the rank",
    ),
]


def test_a_run_s_figures_ride_to_its_summary_beside_the_survey_s_own() -> None:
    """A source's per-run measures have one slot, figures by name on the run and on its summary beside the rank's three counts, with an int read as a float.

    A run with none reads as none; a summary carries the survey's three on every line, so the
    pinned line reads and writes the same bytes.
    """

    figures = {"final_reward": 1, "num_turns": 7.0}

    run = Run.model_validate({**RUN, "figures": figures})
    summary = RunSummary.model_validate(
        {**SUMMARY_LINE, "figures": {**SURVEY_FIGURES, **figures}}
    )
    bare = Run.model_validate(RUN)

    assert Run.model_validate(run.model_dump()).figures == figures
    assert '"figures":{"final_reward":1.0,"num_turns":7.0}' in run.model_dump_json()
    assert RunSummary.model_validate_json(summary.model_dump_json()).figures == {
        **SURVEY_FIGURES,
        **figures,
    }
    assert bare.figures == {}
    assert (
        json.loads(RunSummary.model_validate(SUMMARY_LINE).model_dump_json())
        == SUMMARY_LINE
    )


@pytest.mark.parametrize(
    "field",
    [
        "final_stretch_tokens",
        "conversation_tokens",
        "tool_output_tokens",
        "largest_tool_output_tokens",
    ],
)
def test_a_negative_token_count_on_the_rank_is_refused_at_the_field(field: str) -> None:
    """A count below zero is no count: the four token counts of the rank refuse it at the field before any rule reads them.

    Typed as plain integers, a hand-corrupted line whose conversation tokens read -1 and whose
    tool-output tokens made up the difference satisfied the sum rule, and --refilter published
    a shortlist whose reasons said `conversation tokens -1`.
    """

    rank = {**SUMMARY_LINE["rank"], field: -1}

    with pytest.raises(RefusalError) as refusal:
        RunSummary.model_validate({**SUMMARY_LINE, "rank": rank})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["type"]) == (("rank", field), "greater_than_equal")


@pytest.mark.parametrize(("moved", "reason"), MISMATCHED_COUNTS)
def test_a_summary_whose_token_counts_do_not_add_up_is_refused_at_the_rule(
    moved: dict[str, int], reason: str
) -> None:
    """A line whose counts break the split, the largest output or the figures' copy is refused with the rule's words, so one count is never written as two.

    The conversation tokens and the tool-output tokens are the run's tokens split in two, the
    largest output is within the latter, and the figures carry the same three counts. The pinned
    line reads: 61 conversation tokens and 10 of tool output make its 71, the largest output 6.
    """

    rank = {**SUMMARY_LINE["rank"], **moved}

    with pytest.raises(RefusalError) as refusal:
        RunSummary.model_validate({**SUMMARY_LINE, "rank": rank})

    first = refusal.value.error.errors()[0]
    assert first["type"] == "value_error"
    assert reason in first["msg"]


@pytest.mark.parametrize("model", [Run, RunSummary], ids=["run", "summary"])
@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (math.nan, "finite_number"),
        (math.inf, "finite_number"),
        (-math.inf, "finite_number"),
        ("0.5", "float_type"),
        (True, "float_type"),
        (None, "float_type"),
    ],
    ids=["nan", "inf", "negative inf", "a text", "a bool", "a null"],
)
def test_a_figure_that_is_no_finite_float_is_refused_at_its_name_by_kind(
    model: type[BaseModel], value: object, kind: str
) -> None:
    """A figure is a finite float and nothing else: NaN, an infinity, a text, a bool or a null under a measure's name is refused at the field and the name by its kind.

    A lax read would take the text or the bool as a number and let the two non-finite values
    through to a reader that cannot order them.
    """

    with pytest.raises(RefusalError) as refusal:
        model.model_validate({**BASE_RECORD[model], "figures": {"final_reward": value}})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["type"]) == (("figures", "final_reward"), kind)


# A field part's columns as a registry declares them: a CSV table keyed by the run column, matched against the run's source id, the domain column its text.
FIELD: dict[str, object] = {
    "table": "tables/domains.csv",
    "format": "csv",
    "key": "run",
    "key_from": "source_id",
    "value": "domain",
}


# The repository both parts are hosted by, a folder on disk at one dateless revision: built in memory, nothing read.
REPOSITORY_PART: dict[str, object] = {
    "host": "disk",
    "repository": "/example/companion",
    "revisions": [{"since": None, "commit": "0" * 40}],
}


# A companion as a registry declares one: the opener part with its file prep and the field part, both over that repository.
COMPANION: dict[str, object] = {
    "opener": {
        **REPOSITORY_PART,
        "prep": {
            "kind": "file",
            "path": "runs/{task}/instruction.md",
            "strip_leading_comment": False,
            "replaced": None,
            "id_form": None,
        },
    },
    "field": {**REPOSITORY_PART, **FIELD},
}


# The declared part around the companion, as funnel.json holds it.
DECLARED_PART: dict[str, object] = {
    "subsets": [],
    "field_filters": {},
    "skip_files": [],
    "model": None,
}


# A key and a value a declaration plants where a field prep's word belongs: no refusal below, nor its traceback, carries either.
PLANTED_KEY = "/example/planted-key"


PLANTED_VALUE = "/example/planted-value"


def declared_with(field: dict[str, object] | None) -> Declared:
    """The declared part with the companion carrying the field part over the repository with the columns given, or no field part, under the contract's own refusals."""

    companion: dict[str, object] = {"opener": COMPANION["opener"]}
    if field is not None:
        companion["field"] = {**REPOSITORY_PART, **field}

    return validated({**DECLARED_PART, "companion": companion}, Declared)


def test_a_companion_s_field_prep_round_trips_and_is_absent_when_none() -> None:
    """The per-run field has one slot, the field prep on the companion, and a companion without one writes the bytes it wrote before the slot.

    Every pinned funnel from before the slot stands byte for byte and reads back without a
    migration; a declaration carrying the prep writes it as declared.
    """

    with_field = declared_with(FIELD)
    without = declared_with(None)

    assert with_field.companion is not None
    assert with_field.companion.field == FieldFromRepository(
        **REPOSITORY_PART,
        table="tables/domains.csv",
        format="csv",
        key="run",
        key_from="source_id",
        value="domain",
    )
    assert with_field.model_dump(mode="json")["companion"] == COMPANION
    assert without.companion is not None and without.companion.field is None
    assert "field" not in without.model_dump(mode="json")["companion"]
    assert '"field":' not in without.model_dump_json()
    assert Declared.model_validate_json(without.model_dump_json()) == without


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (
            {"table": f"{PLANTED_VALUE}/{{task}}.csv"},
            "companion.field.table: has a table path holding a placeholder",
        ),
        (
            {"table": f"{PLANTED_VALUE}/{{task_kind}}/domains.csv"},
            "companion.field.table: has a table path holding a placeholder",
        ),
        (
            {"table": "runs/planted/instruction.md"},
            "companion.field.table: has a table path in one of the prep's forms",
        ),
        (
            {"format": PLANTED_VALUE},
            "companion.field.format: Input should be 'csv' or 'jsonl'",
        ),
        (
            {"key": ""},
            "companion.field.key: String should have at least 1 character",
        ),
        (
            {"value": " "},
            "companion.field.value: String should match pattern '\\S'",
        ),
        (
            {PLANTED_KEY: PLANTED_VALUE},
            f"companion.field: {place_among({**REPOSITORY_PART, **FIELD}, PLANTED_KEY)}: Extra inputs are not permitted",
        ),
    ],
    ids=[
        "a table path holding the task placeholder",
        "a table path holding the kind placeholder",
        "a table path inside the instruction prep's form",
        "a format outside the two words",
        "an empty key column",
        "a blank value column",
        "a key the prep carries no field for",
    ],
)
def test_a_field_prep_outside_its_contract_is_refused_by_place_and_kind(
    change: dict[str, object], line: str
) -> None:
    """Each refusal is one line naming the field's place and the rule's sentence: a table path is one whole path outside the instruction prep's forms, the format one of two words, the columns names.

    The planted key and value are in no line and in no frame of the formatted traceback: the
    refusal chains pydantic's own error to nothing, since its text quotes the input.
    """

    with pytest.raises(RefusalError) as refused:
        declared_with({**FIELD, **change})

    assert refused.value.problems() == [line]
    said = "".join(traceback.format_exception(refused.value))
    assert PLANTED_KEY not in said and PLANTED_VALUE not in said
    assert refused.value.__cause__ is None and refused.value.__suppress_context__


def test_a_table_inside_the_template_prep_s_folder_form_is_refused_at_the_table() -> (
    None
):
    """Under a template prep the table may be neither the template nor a file of a task folder, the two forms the listing counts: either shifts an id or reads as the instruction."""

    prep = {
        "kind": "template",
        "template": "prompt.txt",
        "folder": "runs/{task}",
        "reads": ["a"],
    }
    for table in ("prompt.txt", "runs/planted/domains.csv"):
        with pytest.raises(RefusalError) as refused:
            validated(
                {
                    **DECLARED_PART,
                    "companion": {
                        "opener": {**REPOSITORY_PART, "prep": prep},
                        "field": {**REPOSITORY_PART, **FIELD, "table": table},
                    },
                },
                Declared,
            )

        assert refused.value.problems() == [
            "companion.field.table: has a table path in one of the prep's forms"
        ]


def test_a_repository_is_declared_in_its_one_spelling_and_the_table_rule_folds_the_case_on_github() -> (
    None
):
    """A repository outside its host's one form is refused at the repository on either part: on disk a trailing slash, a dot segment, a doubled separator or a second leading slash; on github anything but owner/name.

    A dot segment on disk is one the machine's fold removes and one it keeps alike: a lone dot, a
    lone parent segment and a leading parent segment are refused with the folded ones.
    Outside owner/name: a trailing slash, a newline, a dot segment, a leading slash, a third
    component, an owner opening on a hyphen or no slash at all. On github two names differing in
    case are one repository to the table rule, and a name with dots and underscores passes;
    another folder with such a table passes, the two parts then reading two repositories.
    """

    prep = {
        "kind": "file",
        "path": "runs/{task}/instruction.md",
        "strip_leading_comment": False,
        "replaced": None,
        "id_form": None,
    }
    in_form = {**FIELD, "table": "runs/planted/instruction.md"}
    on_github = {
        **REPOSITORY_PART,
        "host": "github",
        "repository": "Example-Org/Example-Set",
    }
    spelled = "has a repository not in its one spelling"
    outside = "has a github repository outside owner/name"
    refused_forms = [
        (REPOSITORY_PART, "/example/companion/", spelled),
        (REPOSITORY_PART, "/example/./companion", spelled),
        (REPOSITORY_PART, "/example/../companion", spelled),
        (REPOSITORY_PART, ".", spelled),
        (REPOSITORY_PART, "..", spelled),
        (REPOSITORY_PART, "../companion", spelled),
        (REPOSITORY_PART, "/example//companion", spelled),
        (REPOSITORY_PART, "//example/companion", spelled),
        (on_github, "example-org/example-set/", outside),
        (on_github, "example-org/example-set\n", outside),
        (on_github, ".", outside),
        (on_github, "..", outside),
        (on_github, "example-org/.", outside),
        (on_github, "example-org/..", outside),
        (on_github, "/example-org/example-set", outside),
        (on_github, "example-org/example-set/extra", outside),
        (on_github, "-example-org/example-set", outside),
        (on_github, "example-org", outside),
    ]
    for part, spelling, reason in refused_forms:
        with pytest.raises(RefusalError) as on_field:
            validated(
                {
                    **DECLARED_PART,
                    "companion": {
                        "opener": {**part, "prep": prep},
                        "field": {**part, **FIELD, "repository": spelling},
                    },
                },
                Declared,
            )
        with pytest.raises(RefusalError) as on_opener:
            validated(
                {
                    **DECLARED_PART,
                    "companion": {
                        "opener": {**part, "prep": prep, "repository": spelling}
                    },
                },
                Declared,
            )

        assert on_field.value.problems() == [f"companion.field.repository: {reason}"], (
            spelling
        )
        assert on_opener.value.problems() == [
            f"companion.opener.{part['host']}.repository: {reason}"
        ], spelling

    with pytest.raises(RefusalError) as cased:
        validated(
            {
                **DECLARED_PART,
                "companion": {
                    "opener": {**on_github, "prep": prep},
                    "field": {
                        **on_github,
                        **in_form,
                        "repository": "EXAMPLE-ORG/example-set",
                    },
                },
            },
            Declared,
        )

    assert cased.value.problems() == [
        "companion.field.table: has a table path in one of the prep's forms"
    ]

    dotted = validated(
        {
            **DECLARED_PART,
            "companion": {
                "opener": {
                    **on_github,
                    "prep": prep,
                    "repository": "example-org/example.set_v2",
                }
            },
        },
        Declared,
    )

    assert dotted.companion is not None and dotted.companion.opener is not None

    other = validated(
        {
            **DECLARED_PART,
            "companion": {
                "opener": {**REPOSITORY_PART, "prep": prep},
                "field": {
                    **REPOSITORY_PART,
                    **in_form,
                    "repository": "/example/companion-2",
                },
            },
        },
        Declared,
    )

    assert other.companion is not None and other.companion.field is not None
    assert other.companion.field.table == "runs/planted/instruction.md"


def test_a_format_missing_from_the_field_prep_is_refused_at_the_field() -> None:
    """A field prep without its format word is refused where the word belongs, so no reader guesses a format from the table's name."""

    with pytest.raises(RefusalError) as refused:
        declared_with({key: value for key, value in FIELD.items() if key != "format"})

    assert refused.value.problems() == ["companion.field.format: Field required"]


# A value a research set's own field may hold where a domain belongs: no refusal below carries it, nor any error behind one.
PLANTED_DOMAIN = "/example/planted-domain"


# The table of an adapter reading its domain per run: the set's own words on the left, the five on the right, None for a task outside them.
DOMAIN_TABLE: dict[str, Domain | None] = {
    "physics": "physics",
    "comp-sci": "cs",
    "earth": None,
}


# The place a row's refusal at the seam names, the source and the survey's position.
AT_ROW = "example-source: row 3"


def stand_in_source(
    pillar: AgenticPillar, domain: DomainDeclaration | None = None
) -> SourceHandle:
    """A source of the pillar with no rows, whose declarations alone the seam reads."""

    return SourceHandle(
        name="example-source",
        record=agentic_source(
            pillar,
            "research" if pillar == "research" else "swe",
            "https://example.com/set",
            "Apache-2.0",
            "private",
        ),
        entries=(),
        columns=(),
        reader=Reader(
            groups=lambda _, __, ___: [], rows=lambda _, __, ___, ____: iter(())
        ),
        version="1",
        run_of=lambda _: Run.model_validate(RUN),
        grading="none",
        domain=domain,
    )


def chain_texts(error: BaseException) -> list[str]:
    """The texts of the error and of every cause and context behind it."""

    texts = []
    seen: BaseException | None = error
    while seen is not None:
        texts.append(str(seen))
        seen = seen.__cause__ or seen.__context__

    return texts


def test_a_research_run_s_domain_rides_to_its_summary_and_a_line_without_one_writes_as_before() -> (
    None
):
    """The domain has one slot, on the run and on its summary, one of five closed words; a line of another pillar reads as none and writes the same bytes.

    A sixth word is refused at the field by the Literal, and the schema the bootstrap emits from
    the model carries the same five as an enum, so the bun side closes the set as the contract does.
    A domain on a run of another pillar is refused by both contracts, so a saved line the refilter
    republishes without the seam meets the rule too.
    """

    run = Run.model_validate({**RUN, "pillar": "research", "domain": "ml"})
    summary = RunSummary.model_validate(
        {**SUMMARY_LINE, "pillar": "research", "domain": "ml"}
    )
    bare = RunSummary.model_validate(SUMMARY_LINE)

    assert Run.model_validate(run.model_dump()).domain == "ml"
    assert '"domain":"ml"' in summary.model_dump_json()
    assert RunSummary.model_validate_json(summary.model_dump_json()).domain == "ml"
    assert bare.domain is None
    assert bare.model_dump_json() == SUMMARY_TEXT

    with pytest.raises(RefusalError) as refusal:
        Run.model_validate({**RUN, "pillar": "research", "domain": "geology"})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["type"]) == (("domain",), "literal_error")
    emitted = Run.model_json_schema()["properties"]["domain"]["anyOf"][0]
    assert emitted == {"enum": list(get_args(Domain)), "type": "string"}

    for model, record in (
        (Run, {**RUN, "pillar": "coding"}),
        (RunSummary, SUMMARY_LINE),
    ):
        with pytest.raises(RefusalError) as refusal:
            model.model_validate({**record, "domain": "ml"})

        first = refusal.value.error.errors()[0]
        assert first["type"] == "value_error"
        assert first["msg"].endswith("a domain is on a research run alone")


def test_the_seam_fills_the_source_s_domain_and_refuses_the_field_s_presence_both_ways() -> (
    None
):
    """A research run carries a domain and no other run does, held at the one seam every read run passes, by the row's place and the kind, under the source's declaration in one of three forms.

    A run's pillar is held to its source's before any fill, so a research declaration never fills
    a run of another pillar. A whole-source word fills a run whose adapter read none and a run
    keeps the word it read; under per run a run with none is refused; under no domain field a run
    carries none and the fact is counted on it, a run with one refused. A research source
    declaring none, a sixth word or a misspelt form, and a source of another pillar declaring one,
    refuse at construction, so forgetting is impossible and the absence is explicit.
    """

    research = Run.model_validate(
        {**RUN, "pillar": "research", "facts": {"retries": 2}}
    )
    coding = Run.model_validate({**RUN, "pillar": "coding"})
    own = research.model_copy(update={"domain": "physics"})
    whole = stand_in_source("research", "ml")
    per_run = stand_in_source("research", PER_RUN)
    no_field = stand_in_source("research", NO_DOMAIN_FIELD)

    assert domained(research, whole, "row 3").domain == "ml"
    assert domained(own, whole, "row 3").domain == "physics"
    assert domained(own, per_run, "row 3") is own
    assert domained(coding, stand_in_source("coding"), "row 3") is coding
    counted = domained(research, no_field, "row 3")
    assert (counted.domain, counted.facts) == (None, {"retries": 2, NO_DOMAIN_FIELD: 1})
    unread = Run.model_validate({**RUN, "pillar": "research", "messages": []})
    assert declared_on(unread, whole).domain == "ml"
    assert declared_on(unread, no_field).facts == {NO_DOMAIN_FIELD: 1}
    assert declared_on(unread, per_run) is unread

    with pytest.raises(RowShapeError, match=f"^{AT_ROW}: {DOMAIN_MISSING}$"):
        domained(research, per_run, "row 3")

    outside = research.model_copy(update={"facts": {DOMAIN_OUTSIDE_FIVE: 1}})
    assert domained(outside, per_run, "row 3") is outside

    with pytest.raises(RowShapeError, match=f"^{AT_ROW}: {DOMAIN_AGAINST_NO_FIELD}$"):
        domained(own, no_field, "row 3")

    with pytest.raises(RowShapeError, match=f"^{AT_ROW}: {PILLAR_AGAINST_SOURCE}$"):
        domained(coding, whole, "row 3")

    for declaration in (None, "geology", "per-run", "no field"):
        with pytest.raises(
            ValueError,
            match=r"^example-source: a research source declares its domain: a word, per run or no domain field$",
        ):
            stand_in_source("research", declaration)

    with pytest.raises(
        ValueError, match=r"^example-source: a domain is declared on a coding source$"
    ):
        stand_in_source("coding", "ml")


def test_a_registry_entry_weighs_what_the_registry_declares_and_one_where_it_declares_none() -> (
    None
):
    """The split of a pillar's target reads every entry's weight as the registry declared it through declared(), 1.0 where it declared none, the owner's rule for an unspecified set.

    A weight outside the contract, zero, negative, infinite, not a number or a boolean, refuses at
    the entry's construction by the field and the kind, never the entry's name, so the split never
    reads one and the refusal carries no stored value.
    """

    source = stand_in_source("coding")

    assert source.weight == 1.0
    assert declared(source, weight=2.0).weight == 2.0
    assert declared(source, weight=0.5).weight == 0.5
    assert declared(source, weight=2).weight == 2.0

    for weight in (0, -1.0, math.inf, math.nan, True):
        with pytest.raises(
            ValueError, match=r"^weight: a positive number is wanted$"
        ) as refused:
            declared(source, weight=weight)

        assert refused.value.__cause__ is None
        assert refused.value.__suppress_context__


def test_a_registry_entry_s_name_is_a_source_name_refused_by_the_field_and_the_kind_never_the_value() -> (
    None
):
    """A declared name outside the contract's SourceName, uppercase, a leading dot or past 64 characters, refuses at the entry's construction by the field and the kind with nothing chained.

    So no record, no artifact and no traceback carries the name; a lowercase name with a dot
    passes as declared.
    """

    source = stand_in_source("coding")

    assert replace(source, name="example-lab.v2").name == "example-lab.v2"

    for name in ("ExampleLab", ".example", "e" * 65):
        with pytest.raises(
            ValueError, match=r"^name: a source name is wanted$"
        ) as refused:
            replace(source, name=name)

        assert refused.value.__cause__ is None
        assert refused.value.__suppress_context__


@pytest.mark.parametrize(
    "value",
    [PLANTED_DOMAIN, [PLANTED_DOMAIN], {"word": PLANTED_DOMAIN}, 7, None],
    ids=["an unlisted word", "a list", "a mapping", "a number", "a null"],
)
def test_the_domain_table_refuses_an_unlisted_or_non_string_value_by_place_and_kind_never_the_value(
    value: object,
) -> None:
    """An adapter's table is data: anything but a listed word is refused under one kind, named with the source alone so the funnel counts the kind over every row.

    The row's own value, a path-shaped one planted here, stands in no line of the refusal nor
    behind it.
    """

    with pytest.raises(
        RowShapeError, match=f"^example-source: {DOMAIN_OUTSIDE_TABLE}$"
    ) as refusal:
        domain_of(DOMAIN_TABLE, value, "example-source")

    assert all(PLANTED_DOMAIN not in text for text in chain_texts(refusal.value))


def test_the_domain_table_maps_a_listed_word_and_the_planted_check_fails_on_a_line_carrying_it() -> (
    None
):
    """The three outcomes of a table: a listed word maps, a word whose row declares the task outside the five gives None with the fact to count, an absent word is the refusal above.

    The leak check's positive control: the planted value stands in the inputs the refusals above
    are read on, and a refusal carrying it fails the check.
    """

    assert domain_of(DOMAIN_TABLE, "comp-sci", "example-source") == "cs"
    assert domain_of(DOMAIN_TABLE, "earth", "example-source") is None
    assert outside_the_five(domain_of(DOMAIN_TABLE, "earth", "example-source")) == {
        DOMAIN_OUTSIDE_FIVE: 1
    }
    assert outside_the_five("cs") == {}
    assert PLANTED_DOMAIN in json.dumps([PLANTED_DOMAIN, {"word": PLANTED_DOMAIN}])

    carrying = RowShapeError(f"example-source: {PLANTED_DOMAIN}")
    assert not all(PLANTED_DOMAIN not in text for text in chain_texts(carrying))


def test_the_per_domain_counts_carry_every_one_of_the_five_or_are_refused_by_how_many_are_missing() -> (
    None
):
    """The research pick's counts list the five domains whole, so a reader of shortlist.json finds every column; a record built with fewer is refused by the count of the missing, a sixth word by the closed key.

    The pick always writes the five; the contract holds a hand-built record to the same.
    """

    counts = {"eligible": 1, "picked": 1, "left_over": 0}
    whole = dict.fromkeys(DOMAINS, counts)

    assert DomainCounts.model_validate({"domains": whole, "no_domain_field": counts})

    with pytest.raises(RefusalError) as refusal:
        DomainCounts.model_validate(
            {
                "domains": {"ml": counts, "cs": counts},
                "no_domain_field": counts,
            }
        )

    first = refusal.value.error.errors()[0]
    assert first["type"] == "value_error"
    assert first["msg"].endswith("3 of the five domains have no counts")

    with pytest.raises(RefusalError) as unknown:
        DomainCounts.model_validate(
            {
                "domains": {**whole, "geology": counts},
                "no_domain_field": counts,
            }
        )

    assert unknown.value.error.errors()[0]["loc"] == ("domains", "geology", "[key]")


def test_a_pick_without_a_source_id_is_refused_at_its_place_by_the_missing_kind() -> (
    None
):
    """A shortlist written before the field, or a pick edited without it, is refused at the pick's place by kind: the reader fills no session's source id from elsewhere, so a build reads it off the shortlist alone."""

    document = json.loads((SURVEY / "shortlist.json").read_text(encoding="utf-8"))
    del document["trajectory_candidates"]["picks"][0]["source_id"]

    with pytest.raises(RefusalError) as refusal:
        Shortlist.model_validate(document)

    assert refusal.value.error is not None
    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["type"]) == (
        ("trajectory_candidates", "picks", 0, "source_id"),
        "missing",
    )


def test_the_domain_order_ranks_the_five_then_a_declared_absence_on_a_research_run_alone() -> (
    None
):
    """The one order every rank and the deduplication's bin read on a research run: the five words in the contract's order, then a run declared without a domain; a run of another pillar has one place whatever it carries.

    Two rows alike in every other key then never rank by the stream's order, and a research task's
    runs of two bins keep one slot each, where a coding task's runs keep one.
    """

    assert [domain_order("research", domain) for domain in DOMAINS] == [0, 1, 2, 3, 4]
    assert domain_order("research", None) == 5
    assert domain_order("coding", None) == 0
    assert domain_order("chat", None) == 0
    assert declared_absent({NO_DOMAIN_FIELD: 1}) and declared_absent(
        {DOMAIN_OUTSIDE_FIVE: 1}
    )
    assert not declared_absent({"retries": 2})


def test_a_research_row_without_a_problem_carries_a_domain_or_a_declared_absence_fact_or_is_refused() -> (
    None
):
    """A research summary line with neither a domain nor either declared-absence fact and no problem is refused at construction, by the kind; with a word, with either fact or with a problem it stands, and a row of another pillar carries none of the three.

    The seam gives every research run a word or a fact and a refused row its problem, so the
    pick's counts never meet a sound research row with none, and no bin for one exists.
    """

    research = {**SUMMARY_LINE, "pillar": "research"}

    with pytest.raises(RefusalError) as refusal:
        RunSummary.model_validate(research)

    first = refusal.value.error.errors()[0]
    assert first["type"] == "value_error"
    assert first["msg"].endswith(
        "a research row without a problem carries a domain or a declared-absence fact"
    )
    assert RunSummary.model_validate({**research, "domain": "ml"}).domain == "ml"
    for fact in (NO_DOMAIN_FIELD, DOMAIN_OUTSIDE_FIVE):
        assert (
            RunSummary.model_validate({**research, "facts": {fact: 1}}).domain is None
        )
    assert (
        RunSummary.model_validate({**research, "problems": ["example problem"]}).domain
        is None
    )
    assert RunSummary.model_validate(SUMMARY_LINE).domain is None


def test_is_blank_reads_the_whitespace_class_from_the_contract_and_leaves_an_ill_formed_string_to_it() -> (
    None
):
    """is_blank is blank for empty and whitespace-alone text, U+0085 included as the contract's engine reads it, and not blank for a lone surrogate, which the engine refuses as string_unicode: that row reaches the contract and is refused by its kind.

    The incident: reading every ValidationError as blank named a planted surrogate row `has an
    empty type` at the survey's row boundary, where the funnel counts the contract's kind.
    """

    texts = ("", " \t", "\u0085", "word\ud800", "\ud800")

    assert [is_blank(text) for text in texts] == [True, True, True, False, False]

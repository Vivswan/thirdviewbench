"""The model tier table over the spellings the sources carry, shipped and by --tiers: placings and precedence, two tables in one process, the flag and its record, each load refusal by place, and the refilter held to the record or re-ranked by --tiers.

A case, a prefix or a suffix a source adds to a model's name would demote a frontier or mid model to
tier 3 silently, a family read inside another word would promote one, two spellings of one family
would count as two diversity buckets, and a refilter under another table than the run's would move
the slots and the shortlist with no trace.
"""

import errno
import hashlib
import json
import shutil
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import DATA, PINNED

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.survey.funnel import Funnel
from thirdviewbench.contracts.survey.shortlist import Pick, Shortlist
from thirdviewbench.contracts.survey.tiers import (
    FileTiers,
    ShippedTiers,
    TiersRan,
)
from thirdviewbench.data.survey import cli
from thirdviewbench.data.survey.refilter import (
    TABLE_WORDS,
    TIERS_REFUSED,
    refilter,
    replaced_table,
    table_named,
)
from thirdviewbench.data.survey.rules import tiers as tiers_module
from thirdviewbench.data.survey.rules.tiers import (
    SHIPPED,
    TierTable,
    read_table,
    shipped_tiers,
)
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.testing import OUTPUTS, options_of, pinnable, written

# The hand-written table over the example models: example-model-a tier 1 unless mini, example-model-b tier 2 by two patterns, every other example model tier 2 under the broad row last.
EXAMPLE = DATA / "example-tiers.yaml"

# The source whose hand-written rows carry example-model-a, -b and -c, all tier 3 under the shipped table, with one task contested by a and b.
SOURCE = "example-issues"

# The registry source the command is given where a stand-in survey runs: the example sources are no registry's.
COMMAND_SOURCE = "deepswe-leaderboard"

# A word planted in a refused file, which no refusal line may carry.
PLANTED = "planted"

# A spelling per family and per edge of the shipped table, with its tier and its family: an org prefix under "/" or "_",
# a version, a date, a size, a reasoning effort, upper and lower case, a codename bare and under its vendor, a family's
# letters inside another word, a version running into more digits or into the family's name, a generation's mini,
# nano or flash form under its own tier-2 row, an older generation of a family, a name no row holds under any case,
# org or date, which is its own family, and the None a chat records.
SPELLINGS = [
    ("claude-opus-4-5-20251101", 1, "claude-opus"),
    ("anthropic/claude-sonnet-4", 1, "claude-sonnet"),
    ("EXAMPLE-MODEL-X-5-1", 3, "EXAMPLE-MODEL-X-5-1"),
    ("Claude Opus 5.5 High", 1, "claude-opus"),
    ("opus-5", 1, "claude-opus"),
    ("opus-4.8", 1, "claude-opus"),
    ("claude-fable-5-1", 1, "claude-fable"),
    ("fable-5-1", 1, "claude-fable"),
    ("example-model-5", 3, "example-model-5"),
    ("example-org/example-model-5.1-codex", 3, "example-org/example-model-5.1-codex"),
    ("example-org_example-model-6", 3, "example-org_example-model-6"),
    ("EXAMPLE-MODEL-6", 3, "EXAMPLE-MODEL-6"),
    ("example-model-6-turbo", 3, "example-model-6-turbo"),
    ("EXAMPLE-MODEL-5 (minimal reasoning)", 3, "EXAMPLE-MODEL-5 (minimal reasoning)"),
    ("example-model-5-mini", 3, "example-model-5-mini"),
    ("EXAMPLE-MODEL-5 mini", 3, "EXAMPLE-MODEL-5 mini"),
    ("example-model-5-nano-2026", 3, "example-model-5-nano-2026"),
    ("mini-example-model-5", 3, "mini-example-model-5"),
    ("example-model-50", 3, "example-model-50"),
    ("example-model-56", 3, "example-model-56"),
    ("gpt-5.4", 1, "gpt-5-or-6"),
    ("openai_gpt-6", 1, "gpt-5-or-6"),
    ("gpt-5-mini", 2, "gpt-mini-or-nano"),
    ("gpt-6-nano", 2, "gpt-mini-or-nano"),
    ("gpt-50", 3, "gpt-50"),
    ("gemini-2.5-pro", 1, "gemini-pro"),
    ("gemini-3-pro-preview", 1, "gemini-pro"),
    ("gemini-4-pro", 1, "gemini-pro"),
    ("gemini-4", 1, "gemini-4"),
    ("gemini-4-flash", 2, "gemini-flash"),
    ("gemini4", 3, "gemini4"),
    ("gemini4-flash", 3, "gemini4-flash"),
    ("example-model-y", 3, "example-model-y"),
    ("gemini-2.5-flash-production", 2, "gemini-flash"),
    ("deepseek-ai/DeepSeek-V3.2", 2, "deepseek"),
    ("Qwen/Qwen3-Coder-480B-A35B-Instruct", 2, "qwen3"),
    ("qwen3.8-27b-xhigh", 2, "qwen3"),
    ("qwen30b", 3, "qwen30b"),
    ("moonshotai/Kimi-K2.5", 2, "kimi"),
    ("zai-org/GLM-5.1-FP8", 2, "glm"),
    ("zai_GLM-5.1", 2, "glm"),
    ("org_glm-5", 2, "glm"),
    ("claude-haiku-4-5", 2, "claude-haiku"),
    ("gemini-2.5-flash-lite", 2, "gemini-flash"),
    ("example-org/example-model-z", 3, "example-org/example-model-z"),
    ("example-model-w-20260101", 3, "example-model-w-20260101"),
    ("MiniMax-M2", 2, "minimax"),
    ("xai/grok-4", 2, "grok"),
    ("gpt-4o", 3, "gpt-4o"),
    ("qwen2.5-coder-32b", 3, "qwen2.5-coder-32b"),
    ("example-model-a", 3, "example-model-a"),
    ("example_model-a", 3, "example_model-a"),
    (None, 3, None),
]

# A spelling per rule of the example table, with its tier and family there and under the shipped table: the tier-1
# row, its unless variant falling through to the broad row, the two-pattern row under another case and separator, the
# broad row, a token read inside another word, a model the shipped table places and this one does not, and None.
EXAMPLE_SPELLINGS = [
    ("example-model-a", (1, "example-a"), (3, "example-model-a")),
    ("example-model-a-mini", (2, "example-other"), (3, "example-model-a-mini")),
    ("Example_Model-B", (2, "example-b"), (3, "Example_Model-B")),
    ("example-model-c", (2, "example-other"), (3, "example-model-c")),
    ("model-ab", (3, "model-ab"), (3, "model-ab")),
    ("claude-opus-5", (3, "claude-opus-5"), (1, "claude-opus")),
    (None, (3, None), (3, None)),
]

# A tiers file per load rule, the planted word in each, and the line the command ends on after the file's path: an
# empty families list, an empty tokens list, a blank pattern, a pattern that compiles bare and not inside the bounds,
# a pattern that compiles nowhere, a family name given twice, a (tokens, unless) pair given twice, a key the row does
# not declare, a tier outside 1 and 2, a name outside the identifier shape, and YAML the loader cannot parse.
REFUSED_FILES = [
    pytest.param(
        "families: []\n",
        "families: List should have at least 1 item after validation, not 0",
        id="an empty families list",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: []\n",
        "families.0.tokens: List should have at least 1 item after validation, not 0",
        id="an empty tokens list",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: [model-a, ' ']\n",
        r"families.0.tokens.1: String should match pattern '\S'",
        id="a blank pattern",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['(?i){PLANTED}']\n",
        "families.0.tokens.0: is no pattern inside the token bounds",
        id="a pattern that compiles bare and not inside the bounds",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: [model-a]\n    unless: ['{PLANTED}(']\n",
        "families.0.unless.0: is no pattern inside the token bounds",
        id="a pattern that compiles nowhere",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['(?P<{PLANTED}>a)', '(?P<{PLANTED}>b)']\n",
        "families.0.tokens: is no pattern inside the token bounds",
        id="two tokens that compile alone and not joined",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['{PLANTED}{{4294967296}}']\n",
        "families.0.tokens.0: is no pattern inside the token bounds",
        id="a repeat count past the engine's bound",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['{PLANTED}{{{'1' * 4301}}}']\n",
        "families.0.tokens.0: is no pattern inside the token bounds",
        id="a repeat count of more digits than int converts",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['{'(' * 2000}{PLANTED}{')' * 2000}']\n",
        "families.0.tokens.0: is no pattern inside the token bounds",
        id="a pattern nested past what the engine compiles",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['[[:digit:]]']\n",
        "families.0.tokens.0: is no pattern inside the token bounds",
        id="a token the compiler warns on",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['model-a)|(?:model-b']\n",
        "families.0.tokens.0: is no pattern inside the token bounds",
        id="a token that closes the group around it",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: true\n    tokens: [model-a]\n",
        "families.0.tier: is no integer",
        id="a tier given as true",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1.0\n    tokens: [model-a]\n",
        "families.0.tier: is no integer",
        id="a tier given as 1.0",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: [model-a]\n"
        f"  - name: {PLANTED}\n    tier: 2\n    tokens: [model-b]\n",
        "families.1.name: names the family entry 1 names",
        id="a family name given twice",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}-a\n    tier: 1\n    tokens: [model-a]\n    unless: [mini]\n"
        f"  - name: {PLANTED}-b\n    tier: 2\n    tokens: [model-a]\n    unless: [mini]\n",
        "families.1: has the tokens and unless of entry 1",
        id="a tokens and unless pair given twice",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: [model-a]\n    {PLANTED}: yes\n",
        "families.0: key 4 of 4: Extra inputs are not permitted",
        id="a key the row does not declare",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 3\n    tokens: [model-a]\n",
        "families.0.tier: Input should be 1 or 2",
        id="a tier outside 1 and 2",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED.title()} A\n    tier: 1\n    tokens: [model-a]\n",
        "families.0.name: String should match pattern '^[a-z][a-z0-9_-]{0,39}$'",
        id="a name outside the identifier shape",
    ),
    pytest.param(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: [{PLANTED}[-_ ]?[56]]\n",
        "YAML: ParserError at line 4, column 21",
        id="a flow-style pattern the loader cannot parse",
    ),
]

# A refilter per recorded table and table given, with its outcome, the run it reproduces under the given table's
# record or the line funnel.json is refused with after its name and the field, and whether the ranking basis moved. A
# --tiers file is taken whatever the record names: under other bytes than the recorded table it re-ranks the folder,
# funnel.json then naming the replaced table beside it. Without --tiers the refilter is held to the shipped table the
# record names, by the same bytes: a record of a --tiers file needs one.
REFILTER_CASES = [
    pytest.param(
        "shipped", "shipped", "shipped", False, id="shipped recorded, bare refilter"
    ),
    pytest.param(
        "shipped",
        "altered shipped",
        "the shipped table changed since this survey; pass --tiers with the table that ran",
        False,
        id="shipped recorded, the shipped file altered",
    ),
    pytest.param(
        "shipped",
        "other file",
        "example",
        True,
        id="shipped recorded, another --tiers file",
    ),
    pytest.param(
        "shipped",
        "shipped by --tiers",
        "shipped",
        False,
        id="shipped recorded, the shipped file by --tiers",
    ),
    pytest.param(
        "file",
        "shipped",
        "this survey ran under a --tiers file; pass --tiers with the table that ran",
        False,
        id="file recorded, bare refilter",
    ),
    pytest.param(
        "file", "same file", "example", False, id="file recorded, the same file"
    ),
    pytest.param(
        "file of the shipped bytes",
        "shipped",
        "this survey ran under a --tiers file; pass --tiers with the table that ran",
        False,
        id="file of the shipped bytes recorded, bare refilter",
    ),
    pytest.param(
        "file", "other file", "example", True, id="file recorded, another --tiers file"
    ),
]

# The tables the module reads once: the shipped file, the example file, and the shipped file given as --tiers.
TABLES = {
    "shipped": shipped_tiers(),
    "example": read_table(EXAMPLE, FileTiers),
    "shipped by --tiers": read_table(SHIPPED, FileTiers),
}

# The table each recorded case's funnel.json names, as the refilter reads it back.
RECORDED_RAN: dict[str, TiersRan] = {
    "shipped": TABLES["shipped"].ran,
    "file": TABLES["example"].ran,
    "file of the shipped bytes": TABLES["shipped by --tiers"].ran,
}

# The stderr line a refilter prints when it re-ranks the folder under other bytes than the table funnel.json named, by the two tables.
MOVED_LINE = "tiers: ranked by {given} in place of {recorded}"

# A tiers file the parser cannot read, each the kind its one line names after the file's name.
UNREADABLE = ["missing", "a folder", "Permission denied"]

# A --tiers path with no name, each a folder: the line names the flag in the name's place, never an empty label.
NAMELESS = ["/", ".", ""]


def sha256_of(path: Path) -> str:
    """The sha256 of the file's bytes, as a run records its table."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def altered_copy(path: Path, folder: Path) -> Path:
    """A copy of the tiers file under the folder with a comment line appended: the same table under other bytes."""

    copy = folder / path.name
    copy.write_bytes(path.read_bytes() + b"# another byte\n")

    return copy


def placing(table: TierTable, session_model: str | None) -> tuple[int, str | None]:
    """The table's tier and family for the model string."""

    return table.tier_of(session_model), table.family_of(session_model)


def bucket_reason(pick: Pick) -> str:
    """The pick's bucket reason, the one naming its family or its model."""

    for reason in pick.reasons:
        if reason.startswith("bucket"):
            return reason

    raise AssertionError("a pick carries its bucket reason")


def picks_of(folder: Path) -> tuple[list[tuple[str | None, int, str]], ...]:
    """The shortlist's trajectory and haystack picks under the folder, each as its model, its tier and its bucket reason."""

    shortlist = Shortlist.model_validate_json(
        (folder / "shortlist.json").read_text(encoding="utf-8")
    )

    return tuple(
        [(pick.session_model, pick.tier, bucket_reason(pick)) for pick in picks]
        for picks in (
            shortlist.trajectory_candidates.picks,
            shortlist.haystack_candidates.picks,
        )
    )


def slots_of(folder: Path) -> dict[str, bool]:
    """Each run's deduplicated answer by source id, from the summaries under the folder."""

    return {
        record["source_id"]: record["filters"]["deduplicated"]
        for record in map(
            json.loads,
            (folder / "summaries.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }


def outputs_of(folder: Path) -> dict[str, bytes]:
    """The survey outputs under the folder by name, the ones there."""

    return {
        name: (folder / name).read_bytes()
        for name in OUTPUTS
        if (folder / name).exists()
    }


def assert_ranked_like(folder: Path, like: Path, ran: FileTiers | ShippedTiers) -> None:
    """Asserts the ranking outputs under the folder are the fresh run's under `like`: the summaries, the lengths, the reach and the hand check byte for byte, the shortlist but for the table it records as `ran`."""

    assert Shortlist.model_validate_json(
        written(folder, "shortlist.json")
    ) == Shortlist.model_validate_json(written(like, "shortlist.json")).model_copy(
        update={"tiers": ran}
    )
    for name in ("summaries.jsonl", "lengths.json", "reach.json", "hand-check.jsonl"):
        assert written(folder, name) == written(like, name), name


@pytest.fixture(scope="module")
def surveyed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Options]:
    """One survey of the example rows under each table, its outputs under a folder of this module's own, which each refilter case copies."""

    root = tmp_path_factory.mktemp("surveyed")
    runs = {}
    for name, table in TABLES.items():
        (root / name.replace(" ", "-")).mkdir()
        options = replace(
            options_of(PINNED, SOURCE, root / name.replace(" ", "-")), tiers=table
        )
        survey(options)
        runs[name] = options

    return runs


def unreadable_at(path: Path, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The state of `kind` at the path: nothing there, a folder under the name, or a file whose read the system refuses, as a read that raises what the system raises."""

    if kind == "a folder":
        path.mkdir()

    if kind == "Permission denied":
        path.write_text("families: []\n", encoding="utf-8")
        read_bytes = Path.read_bytes

        def refused_read(self: Path) -> bytes:
            if self == path:
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            return read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", refused_read)


@pytest.mark.parametrize(
    ("session_model", "tier", "family"),
    SPELLINGS,
    ids=[str(model) for model, _, _ in SPELLINGS],
)
def test_each_family_lands_in_its_tier_whatever_the_case_prefix_or_suffix(
    session_model: str | None, tier: int, family: str | None
) -> None:
    """A tier-1 or tier-2 family of the shipped file is found in the model string under any case and around any org, version or size, as whole tokens only, and every spelling of it names the one family.

    A name no row holds, under any case, org or date, and None are tier 3, each its own family: the
    shipped table the deduplication and the shortlist rank by without --tiers.
    """

    assert placing(TABLES["shipped"], session_model) == (tier, family)


@pytest.mark.parametrize(
    ("session_model", "example", "shipped"),
    EXAMPLE_SPELLINGS,
    ids=[str(model) for model, _, _ in EXAMPLE_SPELLINGS],
)
def test_a_tiers_file_places_by_its_rows_in_order_and_two_tables_in_one_process_never_share_a_placing(
    session_model: str | None,
    example: tuple[int, str | None],
    shipped: tuple[int, str | None],
) -> None:
    """The example file's rows place in the file's order, the unless variant falls through to the broad row last, and a model of the shipped table is tier 3 under it; asked turn about, the two tables answer each from its own cache."""

    assert placing(TABLES["example"], session_model) == example
    assert placing(TABLES["shipped"], session_model) == shipped
    assert placing(TABLES["example"], session_model) == example


def test_tiers_replaces_the_shipped_table_whole_on_a_fresh_run_and_each_run_records_its_table(
    surveyed: dict[str, Options], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--tiers FILE reaches the run as the file's table and its absence as the shipped file's, each recorded in funnel.json and shortlist.json by its source and the sha256 of its bytes.

    Under the example table the contested task's slot and both picks lists move to example-model-a,
    the hand check alone unmoved. The haystack lists example-model-b's run first there: the two
    whole runs it holds tie at 56 conversation tokens (62 and 68 tokens whole, the difference tool
    output, which no pick reads), so the raw_session_sha256 breaks the tie; the haystack ranks by length and
    id alone, never by tier.
    """

    taken: list[Options] = []

    def stand_in_survey(options: Options) -> Funnel:
        taken.append(options)
        return Funnel.model_validate_json(
            (surveyed["shipped"].out / "funnel.json").read_text(encoding="utf-8")
        )

    monkeypatch.setattr(cli, "survey", stand_in_survey)
    for flags in ((), ("--tiers", str(EXAMPLE))):
        args = build_parser().parse_args(
            ["survey", COMMAND_SOURCE, "--out", str(tmp_path / "out"), *flags]
        )
        args.run(args)

    shipped_ran = ShippedTiers(ref=sha256_of(SHIPPED))
    example_ran = FileTiers(ref=sha256_of(EXAMPLE))
    assert [options.tiers.ran for options in taken] == [shipped_ran, example_ran]
    assert taken[1].tiers.families == TABLES["example"].families

    shipped, example = (surveyed[name].out for name in ("shipped", "example"))
    for folder, ran in ((shipped, shipped_ran), (example, example_ran)):
        for name in ("funnel.json", "shortlist.json"):
            assert json.loads(written(folder, name))["tiers"] == ran.model_dump(), name

    bucket = "repository=c18f332e204503d8b24d313f64448e652e9e5985b6671f5d3da3a4964e2c757b, kind=issue, language=python, length=under 4k"
    assert picks_of(shipped) == (
        [
            ("example-model-b", 3, f"bucket: family=example-model-b, {bucket}"),
            ("example-model-c", 3, f"bucket: family=example-model-c, {bucket}"),
        ],
        [
            ("example-model-a", 3, "bucket: model=example-model-a"),
            ("example-model-a", 3, "bucket: model=example-model-a"),
        ],
    )
    assert picks_of(example) == (
        [
            ("example-model-a", 1, f"bucket: family=example-a, {bucket}"),
            ("example-model-c", 2, f"bucket: family=example-other, {bucket}"),
        ],
        [
            ("example-model-b", 2, "bucket: model=example-model-b"),
            ("example-model-a", 1, "bucket: model=example-model-a"),
        ],
    )
    assert (slots_of(shipped)["run-0001"], slots_of(shipped)["run-0002"]) == (
        False,
        True,
    )
    assert (slots_of(example)["run-0001"], slots_of(example)["run-0002"]) == (
        True,
        False,
    )
    assert written(shipped, "hand-check.jsonl") == written(example, "hand-check.jsonl")


@pytest.mark.parametrize(("text", "line"), REFUSED_FILES)
def test_a_tiers_file_outside_its_contract_ends_the_command_at_the_parser_by_place_and_kind_never_by_its_text(
    text: str, line: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each rule of the file's contract and the loader's refuses at the parser, exit 2, one line naming the flag, the file by its name, the place in it and the kind, with no word of the file and no folder on it."""

    path = tmp_path / "tiers.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            [
                "survey",
                COMMAND_SOURCE,
                "--out",
                str(tmp_path / "out"),
                "--tiers",
                str(path),
            ]
        )

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert path.is_absolute()
    assert err.rstrip().endswith(f"error: argument --tiers: {path.name}: {line}")
    assert str(path.parent) not in err
    assert PLANTED not in err
    assert "Warning" not in err


def test_a_token_the_compiler_warns_on_is_refused_by_position_and_the_warning_reaches_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A nested set, [[:digit:]], compiles with a FutureWarning naming the compiling module's path, on a token the table would otherwise take: the warning is the refusal, by position, raised to no one and printed nowhere."""

    path = tmp_path / "tiers.yaml"
    path.write_text(
        f"families:\n  - name: {PLANTED}\n    tier: 1\n    tokens: ['[[:digit:]]']\n",
        encoding="utf-8",
    )

    with (
        warnings.catch_warnings(record=True) as raised,
        pytest.raises(SystemExit) as refused,
    ):
        warnings.simplefilter("always")
        build_parser().parse_args(
            [
                "survey",
                COMMAND_SOURCE,
                "--out",
                str(tmp_path / "out"),
                "--tiers",
                str(path),
            ]
        )

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert err.rstrip().endswith(
        "error: argument --tiers: tiers.yaml: families.0.tokens.0: is no pattern inside the token bounds"
    )
    assert raised == []
    assert "Warning" not in err
    assert "survey.py" not in err


def test_an_alternation_inside_a_token_stays_inside_the_bounds(tmp_path: Path) -> None:
    """One token model-a|model-b sits in a group of its own, so each alternative is bounded on both sides: a spelling running either into another word is tier 3, where a token closing the group would have let one escape."""

    path = tmp_path / "tiers.yaml"
    path.write_text(
        "families:\n  - name: example-ab\n    tier: 1\n    tokens: ['model-a|model-b']\n",
        encoding="utf-8",
    )
    table = read_table(path, FileTiers)

    assert {
        model: table.tier_of(model)
        for model in ("example-model-a", "example-model-b", "xmodel-b", "model-ab")
    } == {"example-model-a": 1, "example-model-b": 1, "xmodel-b": 3, "model-ab": 3}


@pytest.mark.parametrize("kind", UNREADABLE)
def test_a_tiers_file_the_parser_cannot_read_is_refused_by_name_and_kind_never_by_path(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A --tiers path with nothing there, a folder there, or a file the system refuses to open ends the command at the parser, exit 2, one line naming the flag, the file's name and the kind, the system's own message and the folder on no line."""

    path = tmp_path / "tiers.yaml"
    unreadable_at(path, kind, monkeypatch)

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            [
                "survey",
                COMMAND_SOURCE,
                "--out",
                str(tmp_path / "out"),
                "--tiers",
                str(path),
            ]
        )

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert err.rstrip().endswith(f"error: argument --tiers: tiers.yaml: {kind}")
    assert str(tmp_path) not in err
    assert "Errno" not in err


@pytest.mark.parametrize("given", NAMELESS, ids=["root", "dot", "empty"])
def test_a_tiers_path_with_no_name_is_refused_as_a_folder_under_the_flag_never_an_empty_label(
    given: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Path.name is empty for /, . and the empty string, each a folder: the one line carries the kind alone after argparse's own naming of the flag, neither the working folder nor an empty label."""

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            ["survey", COMMAND_SOURCE, "--out", str(tmp_path / "out"), "--tiers", given]
        )

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert err.rstrip().endswith("error: argument --tiers: a folder")
    assert ": : " not in err
    assert str(Path.cwd()) not in err


def test_a_missing_shipped_file_ends_a_refilter_at_the_parser_by_name_and_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --tiers the shipped file is read at the parser too, under --refilter as on a fresh run: one gone from the package ends the command, exit 2, naming the flag, the file's name and the kind, never the package's folder."""

    monkeypatch.setattr(tiers_module, "SHIPPED", tmp_path / "gone" / "tiers.yaml")
    args = build_parser().parse_args(
        ["survey", COMMAND_SOURCE, "--out", str(tmp_path / "out"), "--refilter"]
    )

    with pytest.raises(SystemExit) as refused:
        args.run(args)

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert err.rstrip().endswith("error: --tiers: tiers.yaml: missing")
    assert str(tmp_path) not in err


@pytest.mark.parametrize(("recorded", "given", "outcome", "moved"), REFILTER_CASES)
def test_the_refilter_ranks_by_the_recorded_table_or_says_which_table_to_pass(
    surveyed: dict[str, Options],
    recorded: str,
    given: str,
    outcome: str,
    moved: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A refilter ranks by the --tiers file given, re-recorded as that file, or without one by the shipped table funnel.json recorded, held to the same bytes, else refuses by place and says what to pass.

    A run under other bytes than the recorded table names the replaced table in funnel.json and on
    stderr, never silently; one under the recorded bytes names neither. A reproduced run writes the
    six outputs the fresh run under that table wrote, the funnel's flag and the table's record aside;
    a refused one leaves the folder as it was.
    """

    folder = tmp_path / "out"
    bases = {"file": "example", "file of the shipped bytes": "shipped by --tiers"}
    shutil.copytree(surveyed[bases.get(recorded, "shipped")].out, folder)

    monkeypatch.setattr(tiers_module, "SHIPPED", altered_copy(SHIPPED, tmp_path))
    tables: dict[str, Callable[[], TierTable]] = {
        "shipped": lambda: TABLES["shipped"],
        "altered shipped": shipped_tiers,
        "same file": lambda: TABLES["example"],
        "other file": lambda: read_table(altered_copy(EXAMPLE, tmp_path), FileTiers),
        "shipped by --tiers": lambda: TABLES["shipped by --tiers"],
    }
    table = tables[given]()
    options = replace(surveyed["shipped"], out=folder, tiers=table)
    before = outputs_of(folder)
    capsys.readouterr()

    if outcome not in surveyed:
        with pytest.raises(ValueError) as refused:
            refilter(options)

        assert str(refused.value) == f"funnel.json: tiers: {outcome}"
        assert str(folder) not in str(refused.value)
        assert outputs_of(folder) == before
        return

    rebuilt = refilter(options)

    like = surveyed[outcome].out
    fresh = Funnel.model_validate_json(
        (like / "funnel.json").read_text(encoding="utf-8")
    )
    replaced = RECORDED_RAN[recorded] if moved else None
    assert rebuilt.model_copy(update={"wall_seconds": fresh.wall_seconds}) == (
        fresh.model_copy(
            update={"refiltered": True, "tiers": table.ran, "tiers_before": replaced}
        )
    )
    assert written(folder, "funnel.json") == pinnable(
        rebuilt.model_dump_json(indent=2) + "\n"
    )
    assert ("tiers_before" in json.loads(written(folder, "funnel.json"))) is moved
    assert ("tiers: ranked by" in capsys.readouterr().err) is moved
    assert_ranked_like(folder, like, table.ran)


def test_a_refilter_under_another_tiers_file_re_ranks_the_folder_and_moves_the_hold_to_it(
    surveyed: dict[str, Options], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder refiltered with --tiers naming another table than it ranked by is re-ranked under that file, byte for byte the fresh run under it, funnel.json naming the file with the replaced table beside it and one stderr line saying so.

    A bare refilter after it is held to the new record, and the first table by --tiers moves it back
    the same way. The survey folders ranked by an older shipped table are re-ranked this way when the
    table gains families, so a silent re-ranking, or one refused, would leave them on the old table or
    unrecorded.
    """

    folder = tmp_path / "out"
    shutil.copytree(surveyed["shipped"].out, folder)
    shipped = ShippedTiers(ref=sha256_of(SHIPPED))
    example = FileTiers(ref=sha256_of(EXAMPLE))
    capsys.readouterr()

    def under(table: TierTable) -> Options:
        return replace(surveyed["shipped"], out=folder, tiers=table)

    moved = refilter(under(TABLES["example"]))

    assert (moved.tiers, moved.tiers_before) == (example, shipped)
    assert (
        json.loads(written(folder, "funnel.json"))["tiers_before"]
        == shipped.model_dump()
    )
    assert (
        MOVED_LINE.format(
            given=f"the --tiers file {example.ref}",
            recorded=f"the shipped table {shipped.ref}",
        )
        in capsys.readouterr().err.splitlines()
    )
    assert_ranked_like(folder, surveyed["example"].out, example)
    assert written(folder, "shortlist.json") == written(
        surveyed["example"].out, "shortlist.json"
    )
    before = outputs_of(folder)

    with pytest.raises(ValueError) as refused:
        refilter(under(TABLES["shipped"]))

    assert str(refused.value) == (
        "funnel.json: tiers: this survey ran under a --tiers file; pass --tiers with the table that ran"
    )
    assert outputs_of(folder) == before

    held = refilter(under(TABLES["example"]))

    assert (held.tiers, held.tiers_before) == (example, None)
    assert "tiers_before" not in json.loads(written(folder, "funnel.json"))
    assert "tiers:" not in capsys.readouterr().err
    assert_ranked_like(folder, surveyed["example"].out, example)

    back = refilter(under(TABLES["shipped by --tiers"]))

    shipped_file = FileTiers(ref=shipped.ref)
    assert (back.tiers, back.tiers_before) == (shipped_file, example)
    assert (
        MOVED_LINE.format(
            given=f"the --tiers file {shipped.ref}",
            recorded=f"the --tiers file {example.ref}",
        )
        in capsys.readouterr().err.splitlines()
    )
    assert_ranked_like(folder, surveyed["shipped"].out, shipped_file)


def test_the_refilters_words_name_the_two_tables_a_run_writes_and_nothing_else() -> (
    None
):
    """A run writes the shipped table or a --tiers file and nothing else, so the refilter's refusals and lines know those two alone; the words of a table no run writes are gone.

    The live arms stand: each table is named by its kind and its hash, and a table is replaced
    where the refilter ranks by other bytes than the record's, whichever kind recorded them.
    """

    shipped = ShippedTiers(ref="a" * 64)
    file = FileTiers(ref="b" * 64)

    assert set(TIERS_REFUSED) == set(TABLE_WORDS) == {"shipped", "file"}
    assert not any(
        "retired" in words or "no table" in words for words in TABLE_WORDS.values()
    )
    assert not any(
        "retired" in words or "no table" in words for words in TIERS_REFUSED.values()
    )
    assert table_named(shipped) == f"the shipped table {'a' * 64}"
    assert table_named(file) == f"the --tiers file {'b' * 64}"
    assert replaced_table(shipped, ShippedTiers(ref="a" * 64)) is None
    assert replaced_table(file, FileTiers(ref="b" * 64)) is None
    assert replaced_table(shipped, file) == shipped
    assert replaced_table(file, shipped) == file

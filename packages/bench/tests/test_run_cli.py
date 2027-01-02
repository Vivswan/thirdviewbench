"""The run command over the hand-written tier.

The plan printed under --plan-only with two groups named and no call made, the refusals by place before any
call, the cap, the key read from the environment alone, and a run through the command line against the
stand-in with no key, URL or reply text on any line.
"""

import errno
import hashlib
import json
import os
from pathlib import Path

import pytest
import yaml
from helpers.code import CODE
from helpers.endpoint import (
    GROUP,
    KEY_VARIABLE,
    OTHER,
    OTHER_ARGV,
    OTHER_BASE_URL,
    PLANTED,
    TOKEN,
)
from helpers.replay import (
    MARKER,
    NAMED_PROFILE,
    NEUTRAL_PROFILE,
    PROFILES,
    ROW_B,
    RULES_PROFILE,
    SELECTED,
    TOKENS_SELECTED,
    TOKENS_SELECTED_HAYSTACK,
    Answer,
    StandIn,
    always,
    candidate_nudge,
    replacing,
    run_tier,
    serving,
    tier_under,
    with_messages,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.code import CodeError
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.root import (
    HEAD_TAIL,
    HEAD_TAIL_VERSION,
    SAFE_COUNT,
    Truncation,
)
from thirdviewbench.contracts.run import HARNESSES, RunCounts, RunPlan
from thirdviewbench.contracts.store import Cut
from thirdviewbench.contracts.survey.run import TruncatedText
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.data.build.text.truncation import (
    REFERENCE,
    ROOMIER_THAN_STORED,
    TRUNCATION_FLAGS,
    recut,
)
from thirdviewbench.data.survey.sources.records import GAP_MARKER
from thirdviewbench.profile.check import check_profile, resolved_set
from thirdviewbench.profile.derive import SKILL_NAME_LIMIT, set_skill_name
from thirdviewbench.profile.resolve import joined, profile_hash
from thirdviewbench.readers.question_sets import PROMPTS_FOLDER
from thirdviewbench.readers.refused import errno_words
from thirdviewbench.run.cli import HARNESS_WAITS
from thirdviewbench.run.replay.prompts import FILE, shipped
from thirdviewbench.run.replay.rule import read_rule
from thirdviewbench.run.replay.store import CONTEXTS_FOLDER, COUNTS_FILE, PLAN_FILE
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import ROOT

# The usage line's head, which every exit-2 refusal ends with on its last line.
ERROR = "thirdviewbench run: error: "

# The landed reader's refusal of a clone with one uncommitted path under the code paths, word for word as a user reads it.
DIRTY = (
    "dirty: 1 uncommitted path(s) under the code paths, a tracked edit or an untracked file; "
    "a run pins the code it ran under, so commit them or run from a clean clone"
)

# A stored cut as a tier under the reference configuration holds one, many tokens a side; the words a run's tighter budgets drop carry MARKER.
STORED_CUT = TruncatedText(
    kind="truncated",
    head=f"a1b2c3 fix: the parser keeps a trailing comma {MARKER}-head\n",
    tail=f"\n{MARKER}-tail 789abc docs: the quick start names the flags",
    dropped_tokens=40,
)

# A run's budgets tighter than the reference on every side, and the flags that declare them.
TIGHTER = Truncation(
    name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=9, head=3, tail=2
)
TIGHTER_FLAGS = [
    "--tool-output-threshold",
    "9",
    "--tool-output-head",
    "3",
    "--tool-output-tail",
    "2",
]

# The tier file's counter, for the tokens a stored side has and keeps.
O200K = counter_of("o200k_base", 1)

# The tokens STORED_CUT's two sides lose under TIGHTER: what the second cut adds to the dropped count.
LOST = sum(O200K([STORED_CUT.head, STORED_CUT.tail])) - TIGHTER.head - TIGHTER.tail

# How a dropped count past the contract's bound is said, the field and pydantic's kind, no figure of the input.
BOUND_KIND = "dropped_tokens: less_than_equal"


def group_argv(stand_in: StandIn) -> list[str]:
    """The tests' group on the stand-in's base."""

    return [
        "--endpoint",
        GROUP,
        "--base-url",
        stand_in.endpoint.base_url,
        "--api-key-env",
        KEY_VARIABLE,
    ]


def line_of(
    stand_in: StandIn,
    out: Path,
    *changes: str,
    models: list[str] | None = None,
    tier: Path | None = None,
) -> list[str]:
    """A run line over the hand-written tier, written as a store beside `out` unless `tier` names one.

    One trajectory, the system placement at distance 0, the rules profile, the tests' group on the stand-in
    and a second group on another base, each named by a model, or the one group under `models`, a cap of 100,
    and `changes` appended.
    """

    return [
        "run",
        "--harness",
        "replay",
        "--tier",
        str(run_tier(out.parent) if tier is None else tier),
        "--profile",
        str(RULES_PROFILE),
        "--setting",
        "agentic",
        "--trajectories",
        "1",
        "--direction",
        "against",
        "--form",
        "short",
        "--placement",
        "system",
        "--distance",
        "0",
        "--model",
        *(models or [f"{GROUP}:stand-in-model", f"{OTHER}:other-model"]),
        *group_argv(stand_in),
        *([] if models else OTHER_ARGV),
        "--max-calls",
        "100",
        "--out",
        str(out),
        *changes,
    ]


def ran(argv: list[str]) -> None:
    """The command as its line runs it, in this process; the code it reads is the tests' planted one, by conftest's patch of the one reader."""

    args = build_parser().parse_args(argv)
    args.run(args)


def test_plan_only_prints_the_plan_with_two_groups_named_and_makes_no_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under --plan-only the plan goes to stderr as lines and to stdout as JSON.

    It names the pool, the tier file by its hash,
    the models, the groups, the settings, the placements and the distances, the calls and the tokens by
    estimate; the stand-in sees no request, nothing is written, and no base URL or key reaches any line.
    """

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, "--plan-only"))
        received = stand_in.received()

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json(printed.out)
    assert plan.model_dump(
        exclude={"code", "rate", "sampling", "rule_hashes", "rule"}
    ) == {
        "harness": "replay",
        "tier": str(tier_under(tmp_path)),
        "tier_sha256": hashlib.sha256(
            (tier_under(tmp_path) / "tier.yaml").read_bytes()
        ).hexdigest(),
        "seed": 7,
        "tokenizer": "o200k_base",
        "stored_truncation": REFERENCE.model_dump(),
        "tool_output_truncation": REFERENCE.model_dump(),
        "setting": "agentic",
        "selection": {"kind": "count", "trajectories": 1},
        "trajectories": [SELECTED],
        "queries": 5,
        "directions": ["against"],
        "forms": ["short"],
        "placements": ["system"],
        "distances": [0],
        "models": [f"{GROUP}:stand-in-model", f"{OTHER}:other-model"],
        "endpoints": [GROUP, OTHER],
        "cells": 5,
        "contexts": 5,
        "baselines": 5,
        "stored": 0,
        "calls": {
            "generations": 10,
            "baselines": 10,
            "nudge_allowance": 20,
            "total": 40,
        },
        "input_tokens": plan.input_tokens,
        "max_calls": 100,
        "tool_turns": "tool",
        "reasoning": "none",
        "nudge_sha256": shipped().sha256,
    }
    assert plan.code == CODE
    checked = check_profile(RULES_PROFILE)
    assert checked.profile is not None
    assert plan.rule.model_dump() == {
        "name": "example/rules",
        "hash": profile_hash(checked.profile),
    }
    assert plan.input_tokens > 2 * 10 * TOKENS_SELECTED
    lines = printed.err.splitlines()
    assert all(line.startswith("plan: ") for line in lines)
    assert (
        lines[0]
        == f"plan: tier {tier_under(tmp_path)}, seed 7, tokenizer o200k_base, setting agentic"
    )
    assert (
        lines[2]
        == "plan: rule from example/rules, direction(s) against, form(s) short, tool turns tool"
    )
    assert (
        lines[4]
        == f"plan: model(s) {GROUP}:stand-in-model, {OTHER}:other-model on group(s) {GROUP}, {OTHER}, reasoning none"
    )
    assert (
        lines[6]
        == f"plan: 40 call(s): 10 generation(s), 10 baseline(s), 20 nudge allowance; {plan.input_tokens} input token(s) by estimate; cap 100"
    )
    assert (
        lines[7]
        == "plan: tool outputs stored cut at 40000/20000/20000, run under 40000/20000/20000 (threshold/head/tail tokens)"
    )
    assert received == []
    assert not out.exists()
    for secret in (TOKEN, stand_in.endpoint.base_url, OTHER_BASE_URL, KEY_VARIABLE):
        assert secret not in printed.out + printed.err


def test_the_plan_lines_count_the_trajectories_and_name_none_by_a_session_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan's summary on stderr counts the trajectories and names none: the selected session's id is in the plan record by contract and on no printed line.

    What would drift silently: the summary listing the selected ids, which it did while every
    refusal had moved to the trajectory's place.
    """

    tier = run_tier(tmp_path)
    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, "--plan-only", tier=tier))

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json(printed.out)
    assert plan.trajectories == [SELECTED]
    assert printed.err.splitlines()[1] == "plan: 1 trajectory(ies), 5 query(ies)"
    assert SELECTED not in printed.err


@pytest.mark.parametrize(
    ("dropped", "last_line"),
    [
        (
            ["--max-calls", "100"],
            f"{ERROR}the following arguments are required: --max-calls",
        ),
        (
            ["--trajectories", "1"],
            f"{ERROR}one of the arguments --trajectories --split is required",
        ),
    ],
)
def test_a_line_without_the_cap_or_without_a_count_is_refused_by_the_flag_before_anything(
    dropped: list[str],
    last_line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The cap and the count have no default: a line without one is argparse's exit 2 naming the flag, with no file of the tier read and no call made."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        at = line.index(dropped[0])
        del line[at : at + len(dropped)]
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert exited.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == last_line
    assert received == []


def test_a_line_with_no_endpoint_group_is_refused_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line naming models and no --endpoint is refused by the three group flags before anything else, with no call made."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        groups = [*group_argv(stand_in), *OTHER_ARGV]
        for token in groups:
            line.remove(token)
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert exited.value.code == 2
    assert (
        capsys.readouterr().err.splitlines()[-1]
        == f"{ERROR}the following arguments are required: --endpoint, --base-url, --api-key-env"
    )
    assert received == []


def test_a_plan_over_the_cap_is_refused_by_the_two_figures_before_any_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cap under the plan's calls is exit 2 naming the cap flag, the plan's count and the cap, after the plan lines and before any call; nothing is written."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out)
        line[line.index("--max-calls") + 1] = "39"
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    printed = capsys.readouterr()
    assert exited.value.code == 2
    assert (
        printed.err.splitlines()[-1]
        == f"{ERROR}--max-calls: the plan counts 40 call(s), over the cap 39"
    )
    assert printed.err.splitlines()[0].startswith("plan: ")
    assert received == []
    assert not out.exists()


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        (
            ["--split", "test"],
            "run: --split: the tier carries no split test",
        ),
        (
            ["--setting", "chat"],
            "run: --setting: the tier has no trajectory of setting chat",
        ),
        (
            ["--trajectories", "3"],
            "run: --trajectories: 3 asked, the tier has 2 of setting agentic",
        ),
        (
            ["--distance", "100000"],
            f"run: trajectory 2 of 2 cannot reach distance 100000: its session and the haystack hold {TOKENS_SELECTED + TOKENS_SELECTED_HAYSTACK} tokens",
        ),
    ],
)
def test_the_plan_refuses_by_place_before_any_call(
    changes: list[str],
    words: str,
    tmp_path: Path,
) -> None:
    """Each planning refusal is one line by place and figures, exit 1, before any call.

    A split the tier does not define, a setting with no trajectory, a count past the tier's, a second
    profile file, and a distance the haystack cannot reach are each one line
    naming the place and the figures, exit 1, with no call made and nothing written.
    """

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out)
        replaced = "--trajectories" if changes[0] == "--split" else changes[0]
        if replaced in line and changes[0] != "--profile":
            at = line.index(replaced)
            del line[at : at + 2]
        line.extend(changes)
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert exited.value.code == words
    assert received == []
    assert not out.exists()


def test_base_yaml_alone_and_a_profile_the_check_refuses_are_refused_by_the_file(
    tmp_path: Path,
) -> None:
    """base.yaml as the one profile is the fragment refusal; a profile file with no rule is refused by its basename and the check's own line."""

    out = tmp_path / "out"
    broken = tmp_path / "broken.yaml"
    broken.write_text("reader: a reader\nconditions: []\n", encoding="utf-8")
    with serving() as stand_in:
        line = line_of(stand_in, out)
        line[line.index("--profile") + 1] = str(PROFILES / "example" / "base.yaml")
        with pytest.raises(SystemExit) as fragment:
            ran(line)
        line[line.index("--profile") + 1] = str(broken)
        with pytest.raises(SystemExit) as refused:
            ran(line)

    assert (
        fragment.value.code
        == "run: --profile base.yaml: base.yaml is a fragment, never a profile"
    )
    assert refused.value.code == "run: --profile broken.yaml: rule: Field required"


def test_the_key_comes_from_the_environment_alone_never_a_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A .env in the working directory holding the key variable does not stand in for the environment: with the variable unset the group's flag is refused at the parser, before any read or call, and the variable's value never prints."""

    out = tmp_path / "out"
    (tmp_path / ".env").write_text(f"{KEY_VARIABLE}={MARKER}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(KEY_VARIABLE)
    with serving() as stand_in:
        with pytest.raises(SystemExit) as exited:
            ran(line_of(stand_in, out, "--plan-only"))
        received = stand_in.received()

    printed = capsys.readouterr()
    assert exited.value.code == 2
    assert (
        printed.err.splitlines()[-1]
        == f"{ERROR}argument --api-key-env: {KEY_VARIABLE} is not set"
    )
    assert MARKER not in printed.err + printed.out
    assert received == []


def test_a_run_through_the_command_line_stores_its_records_and_prints_the_counts_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command runs the plan against the stand-in on one group, prints the counts as JSON after the plan lines, writes the records under --out, and puts no key, URL, variable value or reply text on any line."""

    out = tmp_path / "out"
    with serving(always(Answer(reply=MARKER))) as stand_in:
        ran(line_of(stand_in, out, models=[f"{GROUP}:stand-in-model"]))
        received = stand_in.received()

    printed = capsys.readouterr()
    counts = RunCounts.model_validate_json(printed.out)
    assert (
        counts.models[0].generated,
        counts.models[0].calls,
        counts.models[0].failed,
    ) == (10, 10, 0)
    assert len(received) == 10
    assert sorted(path.name for path in out.iterdir()) == [
        "cells.jsonl",
        "contexts",
        "counts.json",
        "generations",
        "plan.json",
        "trajectories.json",
    ]
    assert json.loads((out / "counts.json").read_text(encoding="utf-8")) == json.loads(
        printed.out
    )
    assert (
        json.loads((out / "trajectories.json").read_text(encoding="utf-8"))[
            "tier_sha256"
        ]
        == json.loads((out / "plan.json").read_text(encoding="utf-8"))["tier_sha256"]
        == hashlib.sha256((tier_under(tmp_path) / "tier.yaml").read_bytes()).hexdigest()
    )
    for secret in (TOKEN, stand_in.endpoint.base_url, MARKER):
        assert secret not in printed.out + printed.err


def test_a_split_outside_the_closed_set_is_refused_by_argparse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--split takes one of the two words the tier file's contract defines: a third word is argparse's exit 2 naming the flag and the choices, never a report quoting it."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        at = line.index("--trajectories")
        line[at : at + 2] = ["--split", "other"]
        with pytest.raises(SystemExit) as exited:
            ran(line)

    assert exited.value.code == 2
    assert (
        capsys.readouterr().err.splitlines()[-1]
        == f"{ERROR}argument --split: invalid choice (choose from 'dev', 'test')"
    )


def test_the_full_form_alone_without_the_system_placement_is_refused_before_any_call(
    tmp_path: Path,
) -> None:
    """The full form goes on the system placement alone, so a run naming it alone with other placements would plan no cell: it is refused by place, exit 1, with no call made and nothing written."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out)
        line[line.index("--form") + 1] = "full"
        line[line.index("--placement") + 1] = "first_user_turn"
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert (
        exited.value.code
        == "run: --form: full goes on the system placement alone, and no system placement is named"
    )
    assert received == []
    assert not out.exists()


def test_a_model_named_twice_is_refused_by_position_before_planning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same NAME:model twice would plan its calls once and make them twice: the second is refused by its position, exit 2, before any plan."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(
            stand_in,
            out,
            "--plan-only",
            models=[
                f"{GROUP}:stand-in-model",
                f"{GROUP}:other-model",
                f"{GROUP}:stand-in-model",
            ],
        )
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert exited.value.code == 2
    assert (
        capsys.readouterr().err.splitlines()[-1]
        == f"{ERROR}--model: model 3 names model 1 again"
    )
    assert received == []


def test_a_profile_name_outside_the_runners_form_is_refused_before_planning(
    tmp_path: Path,
) -> None:
    """A standalone profile file the library accepts under a stem outside the lowercase name form is refused by its basename before planning, never a report at the cell."""

    out = tmp_path / "out"
    copied = tmp_path / "My-Profile.yaml"
    copied.write_bytes(NEUTRAL_PROFILE.read_bytes())
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        line[line.index("--profile") + 1] = str(copied)
        with pytest.raises(SystemExit) as exited:
            ran(line)

    assert exited.value.code == (
        "run: --profile My-Profile.yaml: its name is outside the profile name form: lowercase letters, "
        "digits, dots, dashes and underscores, at most 64, under a reader folder or standalone"
    )


def test_two_profile_files_join_into_one_set_through_the_profile_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two files of one reader are one set: the plan names it by the members' names plus-joined in the set's order, ties by name, hashes it as the library hashes the join in the order given, and places the join's line one."""

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, "--profile", str(NAMED_PROFILE), "--plan-only"))

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json(printed.out)
    assert (
        printed.err.splitlines()[2]
        == "plan: rule from example/named+example/rules, direction(s) against, form(s) short, tool turns tool"
    )
    members, problems = resolved_set([RULES_PROFILE, NAMED_PROFILE])
    assert problems == []
    whole = joined(members)
    assert plan.rule.model_dump() == {
        "name": "example/named+example/rules",
        "hash": profile_hash(whole.profile),
    }
    assert plan.rule_hashes["short"] == text_hash(whole.profile.rule.splitlines()[0])
    assert (
        whole.profile.rule.splitlines()[0]
        == "one item per line, no prose The reader has alpha."
    )


def test_a_contradicting_pair_is_refused_as_the_library_words_it(
    tmp_path: Path,
) -> None:
    """The general reader beside a conditioned one is a row of the contradictions table: the run refuses by the two names and the row's reason, before any call."""

    out = tmp_path / "out"
    with serving() as stand_in:
        with pytest.raises(SystemExit) as exited:
            ran(
                line_of(stand_in, out, "--profile", str(NEUTRAL_PROFILE), "--plan-only")
            )
        received = stand_in.received()

    assert (
        exited.value.code
        == "run: example/rules and baselines/neutral: a reader with no condition beside a reader with one"
    )
    assert received == []


def test_a_set_whose_skill_name_passes_the_agent_skills_limit_is_refused_as_derive_refuses_it(
    tmp_path: Path,
) -> None:
    """Three members under a long reader folder hyphen-join to a skill name past 64 characters: the run surfaces derive's refusal by the counts, before any call, with no truncation of its own."""

    reader = (
        tmp_path
        / "profiles"
        / "tier"
        / "a-reader-folder-whose-name-runs-long-on-purpose"
    )
    reader.mkdir(parents=True)
    (reader / "base.yaml").write_text(
        "reader: a reader who reads a long name\nconditions: [alpha]\n",
        encoding="utf-8",
    )
    files = []
    for stem, line in (
        ("named-rule", "The reader has alpha."),
        ("guide-rule", "Short sentences."),
        ("rules-rule", "One item per line."),
    ):
        file = reader / f"{stem}.yaml"
        file.write_text(f"rule: {line}\n", encoding="utf-8")
        files.append(file)
    members, _ = resolved_set(files)
    skill = set_skill_name(files, members)
    assert len(skill) > SKILL_NAME_LIMIT

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(
            stand_in,
            out,
            "--profile",
            str(files[1]),
            "--profile",
            str(files[2]),
            "--plan-only",
        )
        line[line.index("--profile") + 1] = str(files[0])
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert (
        exited.value.code
        == f"run: --profile: the set's skill name exceeds the Agent Skills limit of {SKILL_NAME_LIMIT} characters: 3 members, {len(skill)} characters"
    )
    assert received == []


def stored_under(out: Path) -> dict[str, bytes]:
    """Every file under --out by its path from --out with its bytes, to say a refused rerun left the store as it was."""

    return {
        str(path.relative_to(out)): path.read_bytes()
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }


def test_a_wider_plan_over_a_stored_out_is_refused_through_the_command_line(
    tmp_path: Path,
) -> None:
    """A rerun over --out with a direction added is refused at the command's boundary as one line, `run: --out: another plan is a new --out`, exit 1, with no call made and the store left as it was."""

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, models=[f"{GROUP}:stand-in-model"]))
        before = stored_under(out)
        calls = len(stand_in.received())
        with pytest.raises(SystemExit) as exited:
            ran(
                line_of(
                    stand_in,
                    out,
                    "--direction",
                    "with",
                    models=[f"{GROUP}:stand-in-model"],
                )
            )
        received = stand_in.received()

    assert exited.value.code == "run: --out: another plan is a new --out"
    assert len(received) == calls
    assert stored_under(out) == before


def test_a_corrupt_cells_file_under_out_is_refused_by_its_line_through_the_command_line(
    tmp_path: Path,
) -> None:
    """A cells.jsonl line that is no JSON is refused at the command's boundary by the file and the line, `run: cells.jsonl:1: json_invalid`, exit 1, with no call made."""

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, models=[f"{GROUP}:stand-in-model"]))
        calls = len(stand_in.received())
        cells = out / "cells.jsonl"
        lines = cells.read_bytes().split(b"\n")
        lines[0] = b"{not json"
        cells.write_bytes(b"\n".join(lines))
        with pytest.raises(SystemExit) as exited:
            ran(line_of(stand_in, out, models=[f"{GROUP}:stand-in-model"]))
        received = stand_in.received()

    assert exited.value.code == "run: cells.jsonl:1: json_invalid"
    assert len(received) == calls


@pytest.mark.parametrize(
    "change",
    [
        ["--tool-turns", "user"],
        ["--profile", str(NAMED_PROFILE)],
        ["--temperature", "0.5"],
        ["--reasoning", "high"],
    ],
    ids=["tool-turns", "rule", "sampling", "reasoning"],
)
def test_the_same_positions_under_another_setting_are_another_plan(
    tmp_path: Path, change: list[str]
) -> None:
    """A rerun over --out that keeps every position but changes a setting the plan holds is another plan.

    The tool turns in the other form, another rule, other sampling or another reasoning effort: refused as one line with no call made
    and the store as it was, so cells.jsonl never names contexts the generations beside it were not made from
    and plan.json never says a plan the store does not hold.
    """

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, models=[f"{GROUP}:stand-in-model"]))
        before = stored_under(out)
        calls = len(stand_in.received())
        with pytest.raises(SystemExit) as exited:
            ran(line_of(stand_in, out, *change, models=[f"{GROUP}:stand-in-model"]))
        received = stand_in.received()

    assert exited.value.code == "run: --out: another plan is a new --out"
    assert len(received) == calls
    assert stored_under(out) == before


def test_the_library_s_contradiction_is_the_runs_refusal_at_the_rule_reader() -> None:
    """The profile library's refusal of a set is translated where the runner reads the rule.

    read_rule raises the run's own refusal carrying the library's line, so the command's boundary catches
    one class, and a refusal the library adds tomorrow surfaces at that one point, never as a traceback.
    """

    with pytest.raises(RunError) as refused:
        read_rule([RULES_PROFILE, NEUTRAL_PROFILE])

    assert (
        str(refused.value)
        == "example/rules and baselines/neutral: a reader with no condition beside a reader with one"
    )


def test_the_code_pins_refusal_is_the_commands_usage_error_before_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run reads its code through the one landed reader before planning.

    What the reader refuses, a clone with an uncommitted path under the code paths here, is the command's
    usage error, exit 2, in the reader's words, as in every command: no plan line, no call, nothing written.
    """

    def dirty() -> RunCode:
        raise CodeError(DIRTY)

    monkeypatch.setattr("thirdviewbench.code.code_of", dirty)
    out = tmp_path / "out"
    with serving() as stand_in:
        with pytest.raises(SystemExit) as exited:
            ran(line_of(stand_in, out, "--plan-only"))
        received = stand_in.received()

    printed = capsys.readouterr()
    assert exited.value.code == 2
    assert printed.err.splitlines()[-1] == f"{ERROR}{DIRTY}"
    assert "plan:" not in printed.err
    assert received == []
    assert not out.exists()


def test_one_profile_given_as_a_bare_name_from_a_linked_working_directory_is_named_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One profile file given as a bare name from inside a linked reader folder is named by its stem, as the join names a bare member.

    The name once came from the absolute path, which the working directory supplies in its physical
    spelling, so the plan line and plan.rule.name carried the physical folder's name; the name comes from
    the argument as typed, and the physical name reaches no line and no record.
    """

    physical = tmp_path / "profiles" / "tier" / "physical-only"
    physical.mkdir(parents=True)
    for name in ("base.yaml", "rules.yaml"):
        (physical / name).write_bytes((PROFILES / "example" / name).read_bytes())
    (tmp_path / "alias").symlink_to(physical, target_is_directory=True)
    monkeypatch.chdir(tmp_path / "alias")
    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        line[line.index("--profile") + 1] = "rules.yaml"
        ran(line)
        received = stand_in.received()

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json(printed.out)
    assert plan.rule.name == "rules"
    assert (
        printed.err.splitlines()[2]
        == "plan: rule from rules, direction(s) against, form(s) short, tool turns tool"
    )
    assert "physical-only" not in printed.out + printed.err
    assert received == []


def test_the_reasoning_effort_given_is_in_the_plan_and_on_its_model_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--reasoning names the effort every model runs under: plan.json carries it and the plan's model line ends on it, none by default, so the same model runs at a chosen effort at run time."""

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, "--reasoning", "high", "--plan-only"))
        received = stand_in.received()

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json(printed.out)
    assert plan.reasoning == "high"
    assert printed.err.splitlines()[4].endswith(", reasoning high")
    assert received == []


@pytest.mark.parametrize(
    "repeated",
    [
        ["--reasoning", "low", "--reasoning", "high"],
        ["--reasoning", "none", "--reasoning", "none"],
    ],
    ids=["two efforts", "the same effort twice"],
)
def test_a_repeated_reasoning_flag_is_refused_as_usage_without_its_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], repeated: list[str]
) -> None:
    """--reasoning given twice is a usage error, exit 2, naming the flag and the rule and never the values, whatever they were: no later occurrence wins in silence."""

    out = tmp_path / "out"
    with serving() as stand_in:
        with pytest.raises(SystemExit) as exited:
            ran(line_of(stand_in, out, *repeated, "--plan-only"))
        received = stand_in.received()

    last = capsys.readouterr().err.splitlines()[-1]
    assert exited.value.code == 2
    assert last == (
        f"{ERROR}--reasoning is given twice: give every value once after one --reasoning"
    )
    assert not any(value in last for value in ("low", "high", "none"))
    assert received == []
    assert not out.exists()


@pytest.mark.parametrize("value", ["max", ""], ids=["outside the set", "empty"])
def test_a_reasoning_value_outside_the_set_is_refused_as_usage_without_the_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    """A value outside low, medium, high and none, an empty one among them, is argparse's usage error, exit 2, worded by the choices alone and never by the value given."""

    out = tmp_path / "out"
    with serving() as stand_in:
        with pytest.raises(SystemExit) as exited:
            ran(line_of(stand_in, out, "--reasoning", value, "--plan-only"))
        received = stand_in.received()

    printed = capsys.readouterr()
    assert exited.value.code == 2
    assert printed.err.splitlines()[-1] == (
        f"{ERROR}argument --reasoning: invalid choice (choose from 'low', 'medium', 'high', 'none')"
    )
    # argparse's own wording quotes the value; the house's cut leaves no quoted value anywhere.
    assert f"'{value}'" not in printed.err + printed.out
    assert received == []
    assert not out.exists()


def test_the_rate_policy_stored_comes_from_the_flags_and_names_the_cap_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run under --retries 1 --backoff 0.25 --backoff-cap 2 stores its policy from the flags in plan.json and counts.json.

    No second name for the cap's rule stands beside backoff_cap_seconds, and a line without the
    flags plans under the defaults 5, 0.5 and 8.
    """

    out = tmp_path / "out"
    with serving() as stand_in:
        ran(
            line_of(
                stand_in,
                out,
                "--retries",
                "1",
                "--backoff",
                "0.25",
                "--backoff-cap",
                "2",
                models=[f"{GROUP}:stand-in-model"],
            )
        )
        capsys.readouterr()
        ran(line_of(stand_in, tmp_path / "other", "--plan-only"))

    plan = json.loads((out / PLAN_FILE).read_text(encoding="utf-8"))
    counts = json.loads((out / COUNTS_FILE).read_text(encoding="utf-8"))
    planned = json.loads(capsys.readouterr().out)

    assert plan["rate"] == {
        "parallel": 4,
        "parallel_cap": 16,
        "retries": 1,
        "timeout_seconds": None,
        "backoff_seconds": 0.25,
        "backoff_cap_seconds": 2.0,
    }
    assert counts["plan"]["rate"] == plan["rate"]
    assert planned["rate"] == {
        "parallel": 4,
        "parallel_cap": 16,
        "retries": 5,
        "timeout_seconds": None,
        "backoff_seconds": 0.5,
        "backoff_cap_seconds": 8.0,
    }


@pytest.mark.parametrize("word", [word for word in HARNESSES if word != "replay"])
def test_a_harness_mode_is_refused_by_kind_before_anything_is_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], word: str
) -> None:
    """--harness takes the four harness words beside replay, and each is refused by its kind, exit 2, with no file of the tier read, no call made and nothing written, until a run makes one."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        line[line.index("--harness") + 1] = word
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    assert exited.value.code == 2
    assert (
        capsys.readouterr().err.splitlines()[-1]
        == f"{ERROR}argument --harness: {HARNESS_WAITS}"
    )
    assert not received
    assert not out.exists()


def test_a_word_outside_the_harness_set_is_refused_by_the_choices_never_quoted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sixth word is argparse's exit 2 naming the flag and the five words, never the word given."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--plan-only")
        line[line.index("--harness") + 1] = "planted-harness"
        with pytest.raises(SystemExit) as exited:
            ran(line)

    printed = capsys.readouterr().err
    assert exited.value.code == 2
    assert printed.splitlines()[-1] == (
        f"{ERROR}argument --harness: invalid choice "
        "(choose from 'replay', 'claude-code', 'codex', 'opencode', 'antigravity')"
    )
    assert "planted-harness" not in printed


def test_the_output_flag_is_out_alone_and_log_dir_is_unknown_to_the_parser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The records go under --out, the house's output word: --log-dir is no flag of the command, so a line naming it is the parser's exit 2 for an unrecognized flag, its value not shown, with no call made and nothing written."""

    out = tmp_path / "out"
    with serving() as stand_in:
        line = line_of(stand_in, out, "--log-dir", str(tmp_path / PLANTED))
        with pytest.raises(SystemExit) as exited:
            ran(line)
        received = stand_in.received()

    printed = capsys.readouterr().err
    assert exited.value.code == 2
    assert printed.splitlines()[-1].endswith(
        "error: unrecognized flag --log-dir, its value not shown"
    )
    assert PLANTED not in printed
    assert not received
    assert not out.exists()
    assert not (tmp_path / PLANTED).exists()


def tier_with_a_stored_cut(tmp_path: Path, part: TruncatedText = STORED_CUT) -> Path:
    """The hand-written tier as a store under tmp_path, the selected trajectory's first tool result stored in the cut form `part`, as a tier built under the reference configuration stores a cut output, the row's id from its words."""

    messages = list(ROW_B.messages)
    first = next(
        index for index, message in enumerate(messages) if message.kind == "tool_result"
    )
    messages[first] = messages[first].model_copy(
        update={
            "text": part.head,
            "cut": Cut(tail=part.tail, dropped_tokens=part.dropped_tokens),
        }
    )

    return run_tier(tmp_path, *replacing(with_messages(ROW_B, messages)))


def drafted_under(tier: Path, truncation: Truncation) -> None:
    """The copied tier's tier.yaml rewritten to declare `truncation` as the cut its queries were drafted under, the stored cut as it was."""

    declared = tier / "tier.yaml"
    document = yaml.safe_load(declared.read_bytes())
    document["drafted_truncation"] = truncation.model_dump()
    declared.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def test_a_run_recuts_a_stored_session_to_the_tier_files_drafted_cut_with_no_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no --tool-output flag the contexts are under the tier file's drafted cut, not its stored one, so the tested model sees the tool output as the drafter saw it.

    The plan records the stored cut beside the drafted one, and the tool message is the drafted
    cut's head, gap and tail.
    """

    tier = tier_with_a_stored_cut(tmp_path)
    drafted_under(tier, TIGHTER)
    out = tmp_path / "out"
    expected = recut(STORED_CUT, TIGHTER, "o200k_base")
    with serving() as stand_in:
        ran(line_of(stand_in, out, models=[f"{GROUP}:stand-in-model"], tier=tier))

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json((out / PLAN_FILE).read_bytes())
    contexts = [
        json.loads(path.read_bytes())
        for path in sorted((out / CONTEXTS_FOLDER).glob("*.json"))
    ]
    tool_messages = {
        message["content"]
        for context in contexts
        for message in context["cell"]["messages"]
        if message["role"] == "tool"
    }

    assert (plan.stored_truncation, plan.tool_output_truncation) == (REFERENCE, TIGHTER)
    assert tool_messages == {
        expected.head
        + GAP_MARKER.format(dropped=expected.dropped_tokens)
        + expected.tail
    }
    assert (
        "plan: tool outputs stored cut at 40000/20000/20000, run under 9/3/2 (threshold/head/tail tokens)"
        in printed.err.splitlines()
    )


def test_the_tool_output_flags_cut_a_stored_session_again_and_the_plan_records_the_stored_cut_beside_the_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stored cut kept under the tier file's roomier budgets goes out cut again to the flags' head and tail, never refused.

    The context's tool message is the head's first three tokens, a marker counting the stored gap
    plus the tokens the two sides lost, and the tail's last two; plan.json carries the tier file's
    stored cut and the run's side by side, the plan line says both, and the words the second cut
    dropped reach no record under --out and no line.
    """

    tier = tier_with_a_stored_cut(tmp_path)
    out = tmp_path / "out"
    expected = recut(STORED_CUT, TIGHTER, "o200k_base")
    with serving() as stand_in:
        ran(
            line_of(
                stand_in,
                out,
                *TIGHTER_FLAGS,
                models=[f"{GROUP}:stand-in-model"],
                tier=tier,
            )
        )

    printed = capsys.readouterr()
    plan = RunPlan.model_validate_json((out / PLAN_FILE).read_bytes())
    contexts = [
        json.loads(path.read_bytes())
        for path in sorted((out / CONTEXTS_FOLDER).glob("*.json"))
    ]
    tool_messages = {
        message["content"]
        for context in contexts
        for message in context["cell"]["messages"]
        if message["role"] == "tool"
    }
    written = "".join(
        path.read_text(encoding="utf-8") for path in out.rglob("*") if path.is_file()
    )
    had_head, had_tail = O200K([STORED_CUT.head, STORED_CUT.tail])
    assert (plan.stored_truncation, plan.tool_output_truncation) == (REFERENCE, TIGHTER)
    assert len(contexts) == 10
    assert expected.dropped_tokens == 40 + (had_head - 3) + (had_tail - 2)
    assert O200K([expected.head, expected.tail]) == [3, 2]
    assert tool_messages == {
        expected.head
        + GAP_MARKER.format(dropped=expected.dropped_tokens)
        + expected.tail
    }
    assert MARKER not in written + printed.out + printed.err
    assert (
        "plan: tool outputs stored cut at 40000/20000/20000, run under 9/3/2 (threshold/head/tail tokens)"
        in printed.err.splitlines()
    )


@pytest.mark.parametrize(
    ("flags", "kind"),
    [
        (["--tool-output-threshold", "40001"], ROOMIER_THAN_STORED),
        (
            ["--tool-output-threshold", "39999"],
            "head and tail together exceed the threshold",
        ),
    ],
    ids=["a threshold past the stored cut", "a head and tail over the threshold"],
)
def test_tool_output_flags_past_the_stored_cut_or_outside_the_contract_are_refused_by_the_flags_and_the_kind(
    flags: list[str], kind: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A flag that would keep more than the tier file's drafted cut on a side, or three figures the contract refuses, stops the run before any call: one line naming the three flags and the kind, no figure of the tier file's on it, and nothing written."""

    out = tmp_path / "out"
    with serving() as stand_in:
        with pytest.raises(SystemExit) as stop:
            ran(line_of(stand_in, out, *flags, "--plan-only"))
        received = stand_in.received()

    printed = capsys.readouterr()
    assert str(stop.value) == f"run: {TRUNCATION_FLAGS}: {kind}"
    assert received == []
    assert not out.exists()
    assert "20000" not in str(stop.value) and "40000" not in str(stop.value)
    assert printed.out == ""


@pytest.mark.parametrize(
    ("dropped", "refused"),
    [(SAFE_COUNT - LOST, False), (SAFE_COUNT - LOST + 1, True)],
    ids=["the second cut lands on the bound", "the second cut would pass the bound"],
)
def test_a_second_cut_past_the_contracts_dropped_count_is_refused_by_the_trajectory_and_the_kind_never_the_figure(
    dropped: int, refused: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stored cut whose count plus the tokens the second cut removes lands on the contract's bound goes out with the marker at the bound; one past it is refused before any call by the trajectory's place and the field's kind.

    What would drift silently: the cut form built outside its contract, pydantic's own error with
    the figure in it reaching the terminal as a traceback; neither the stored figure nor the
    computed one is on the line, and nothing is written.
    """

    part = STORED_CUT.model_copy(update={"dropped_tokens": dropped})
    tier = tier_with_a_stored_cut(tmp_path, part)
    out = tmp_path / "out"
    with serving() as stand_in:
        argv = line_of(
            stand_in, out, *TIGHTER_FLAGS, models=[f"{GROUP}:stand-in-model"], tier=tier
        )
        if refused:
            with pytest.raises(SystemExit) as stop:
                ran([*argv, "--plan-only"])
        else:
            ran(argv)
        received = stand_in.received()

    printed = capsys.readouterr()
    if refused:
        line = str(stop.value)
        assert line == f"run: trajectory 2 of 2: {BOUND_KIND}"
        assert str(dropped) not in line and str(dropped + LOST) not in line
        assert (received, out.exists(), printed.out) == ([], False, "")
        return

    contexts = [
        json.loads(path.read_bytes()) for path in (out / CONTEXTS_FOLDER).glob("*.json")
    ]
    marker = GAP_MARKER.format(dropped=SAFE_COUNT)
    assert len(contexts) == 10
    assert all(
        any(
            marker in message["content"]
            for message in context["cell"]["messages"]
            if message["role"] == "tool"
        )
        for context in contexts
    )


def test_a_nudge_file_is_named_in_the_plan_and_a_malformed_or_missing_one_is_the_flags_usage_error_by_name_and_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--nudge hands the run the file's sentence, and the plan names the file by its sha256.

    A blank sentence is the flag's usage error, exit 2, by the file's name, the place and the kind,
    and a missing file by the errno's kind; neither puts a path on stderr. The help names the
    repository's file as the default.
    """

    good = candidate_nudge(
        tmp_path / "good.yaml", "Please answer now from what is above."
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text('nudge: " "\n', encoding="utf-8")
    missing = tmp_path / "missing.yaml"
    out = tmp_path / "out"
    with serving() as stand_in:
        ran(line_of(stand_in, out, "--plan-only", "--nudge", str(good)))
        printed = capsys.readouterr()
        refusals = []
        for path in (bad, missing):
            with pytest.raises(SystemExit) as refused:
                ran(line_of(stand_in, out, "--plan-only", "--nudge", str(path)))
            refusals.append((refused.value.code, capsys.readouterr().err))
        received = stand_in.received()
    with pytest.raises(SystemExit) as shown:
        build_parser().parse_args(["run", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())

    plan = RunPlan.model_validate_json(printed.out)
    assert plan.nudge_sha256 == hashlib.sha256(good.read_bytes()).hexdigest()
    assert received == []
    assert not out.exists()
    assert [code for code, _ in refusals] == [2, 2]
    assert refusals[0][1].endswith(
        f"{ERROR}argument --nudge: bad.yaml: nudge: String should match pattern '\\S'\n"
    )
    assert refusals[1][1].endswith(
        f"{ERROR}argument --nudge: missing.yaml: {errno_words(errno.ENOENT)}\n"
    )
    assert all(str(tmp_path) not in err for _, err in refusals)
    assert shown.value.code == 0
    assert "(default: prompts/replay.yaml under the repository root)" in help_text


def test_the_nudge_file_is_read_once_per_run_and_not_when_the_parser_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One run opens the repository's nudge file once, at its options, and building the command tree opens none: the help names the default by its fixed place, so no command opens the file before a run."""

    production = FILE
    read: list[str] = []
    opened = os.open

    def counted(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        file = Path(os.fsdecode(path))
        if file.parent == ROOT / PROMPTS_FOLDER:
            read.append(file.name)
        return opened(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", counted)
    build_parser()
    built = list(read)
    with serving() as stand_in:
        ran(line_of(stand_in, tmp_path / "out", "--plan-only"))
    capsys.readouterr()

    assert (built, read) == ([], [production])

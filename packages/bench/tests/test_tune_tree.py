"""The audit tune command tree over the loop library: `audit tune {prepare,round,report} <leaf>`, every leaf's argv as the operator's runner emits it.

The six plays of tests/helpers/tune_loop.py run through the tree, each argv parsed by the whole
command and run as main() runs one, a refusal a SystemExit of one line under the leaf's path; and
the tree's own shape: the help at each node, a leaf's flags reaching its step as the function's
keywords, the one refusal line, the output guard on --root, and the log's output reaching stdout.
"""

import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import pytest
from helpers.tune_loop import (
    FUNCTIONS,
    Frozen,
    Play,
    edges_refuse_what_does_not_belong,
    locks_kwargs,
    loop_end_to_end,
    loop_with_the_shadow_left_to_later,
    pair,
    records_under,
    round_zero,
    round_zero_reads_the_find_overall_as_the_run_declares_it,
    round_zero_refuses_what_does_not_belong,
)
from pydantic import Field

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.refusal import Contract
from thirdviewbench.data.tune import commands, util
from thirdviewbench.data.tune.prepare import cli as prepare_cli
from thirdviewbench.data.tune.report import cli as report_cli
from thirdviewbench.data.tune.round import cli as round_cli

# Each phase's actions in the order the data thread runs them, as the help lists them, none under a second phase.
LEAVES = {
    "prepare": ["locks", "round0", "shadow", "selftest"],
    "round": ["brief", "validate", "select", "gate", "rounds"],
    "report": ["tradeoff", "lock", "replay", "curve"],
}

# Each step's phase, the rounds log's three steps under round's rounds node.
PHASE_OF = {
    "locks": "prepare",
    "round0": "prepare",
    "shadow": "prepare",
    "selftest": "prepare",
    "brief": "round",
    "validate": "round",
    "select": "round",
    "gate": "round",
    "rounds append": "round",
    "rounds status": "round",
    "rounds verify": "round",
    "tradeoff": "report",
    "lock": "report",
    "replay": "report",
    "curve": "report",
}

# The module each phase's runners import their steps into, where a stand-in for a step goes.
MODULE_OF = {"prepare": prepare_cli, "round": round_cli, "report": report_cli}

# The output guard's words for a --root git would track, as every output flag says them, never with the path.
TRACKED = (
    "inside a checkout where git would track it. Pick a folder outside any checkout, "
    "or one git ignores, such as work/audit."
)

# Every argv shape by its label, as shapes() keys them: one per leaf, and a second for a leaf whose optional flag changes the line.
LABELS = (
    "locks",
    "locks, the route refused",
    "round0",
    "shadow",
    "selftest",
    "brief",
    "validate",
    "select",
    "gate",
    "rounds append",
    "rounds status",
    "rounds verify",
    "tradeoff",
    "lock",
    "replay",
    "curve",
    "curve, with the replay",
)

# The files a leaf names, by stem: each made empty under a folder, enough for the repository's file type.
GIVEN = (
    "loop.json",
    "baseline.yaml",
    "random.json",
    "keyword.json",
    "val.json",
    "sealed-units.jsonl",
    "incumbent.json",
    "candidate.json",
    "other.json",
    "tags.json",
    "salt.txt",
    "questions.yaml",
    "sealed.json",
    "replay.json",
    "proposer.md",
    "trimmer.md",
    "merger.md",
    "refused.txt",
)


# A sentence put in a loop record's field, which the refusal of that record must never carry to stderr.
SENTENCE = "a sentence a record holds and stderr never shows"


class Amount(Contract):
    """A record with one bound a command-line value can break: its refusal's report renders over several lines."""

    amount: float = Field(gt=0, le=1)


class Shape(NamedTuple):
    """One leaf's argv after `audit tune <phase>`, as the operator's runner emits it, and the keywords it reaches its step with."""

    step: str
    argv: list[str]
    keywords: dict[str, object]


def run(*argv: str | Path) -> None:
    """One leaf through the whole command, as main() runs it: `audit tune`, then the phase, the leaf and its flags, every path as the operator types it."""

    args = build_parser().parse_args(["audit", "tune", *map(str, argv)])
    args.run(args)


def repeated(flag: str, values: Sequence[str | Path]) -> list[str]:
    """The flag before each value: a repeatable flag's shape."""

    return [token for value in values for token in (flag, str(value))]


def paired(flag: str, pairs: Sequence[Sequence[str]]) -> list[str]:
    """The flag before each NAME random=RUNS keyword=RUNS triple: a shadow pair's shape."""

    return [token for triple in pairs for token in (flag, *triple)]


def given(flag: str, value: str | Path | None) -> list[str]:
    """The flag with its value, or nothing when none was given, so the leaf's own default stands."""

    return [] if value is None else [flag, str(value)]


class Tree:
    """The fifteen steps as `audit tune <phase> <leaf>` argv, each the shape the operator's runner emits, taking the keywords the library's functions take, so one play runs through either."""

    def locks(
        self,
        root: Path,
        baseline: Path,
        tune: Sequence[str],
        shadow: Sequence[Sequence[str]] = (),
        shadow_refused: Sequence[str] = (),
    ) -> None:
        """Runs `locks --root R --baseline F --tune random=RUNS keyword=RUNS --shadow NAME random=RUNS keyword=RUNS | --shadow-refused NAME=FILE`."""

        run(
            "prepare",
            "locks",
            "--root",
            root,
            "--baseline",
            baseline,
            "--tune",
            *tune,
            *paired("--shadow", shadow),
            *repeated("--shadow-refused", shadow_refused),
        )

    def round0(
        self,
        root: Path,
        baseline: Path,
        val: Path,
        sealed_units: Path,
        template: Sequence[str],
    ) -> None:
        """Runs `round0 --root R --baseline F --val RUNS --sealed-units F --template proposer=F --template trimmer=F --template merger=F`."""

        run(
            "prepare",
            "round0",
            "--root",
            root,
            "--baseline",
            baseline,
            "--val",
            val,
            "--sealed-units",
            sealed_units,
            *repeated("--template", template),
        )

    def shadow(self, loop: Path, shadow: Sequence[Sequence[str]]) -> None:
        """Runs `shadow --loop LOOP --shadow NAME random=RUNS keyword=RUNS, repeatable`."""

        run("prepare", "shadow", "--loop", loop, *paired("--shadow", shadow))

    def selftest(self, loop: Path, val: Path, amount: str | None = None) -> None:
        """Runs `selftest --loop LOOP --val RUNS [--amount A]`."""

        run(
            "prepare",
            "selftest",
            "--loop",
            loop,
            "--val",
            val,
            *given("--amount", amount),
        )

    def brief(
        self,
        loop: Path,
        incumbent: Path,
        salt_file: Path,
        questions: Path,
        threshold: str | None = None,
    ) -> None:
        """Runs `brief --loop LOOP --incumbent REC --salt-file F --questions Q [--threshold T]`."""

        run(
            "round",
            "brief",
            "--loop",
            loop,
            "--incumbent",
            incumbent,
            "--salt-file",
            salt_file,
            "--questions",
            questions,
            *given("--threshold", threshold),
        )

    def validate(self, loop: Path, baseline: Path, candidate: Path, tags: Path) -> None:
        """Runs `validate --loop LOOP --baseline F --candidate F --tags F`."""

        run(
            "round",
            "validate",
            "--loop",
            loop,
            "--baseline",
            baseline,
            "--candidate",
            candidate,
            "--tags",
            tags,
        )

    def select(self, loop: Path, incumbent: Path, candidate: Sequence[Path]) -> None:
        """Runs `select --loop LOOP --incumbent REC --candidate REC, --candidate repeatable`."""

        run(
            "round",
            "select",
            "--loop",
            loop,
            "--incumbent",
            incumbent,
            *repeated("--candidate", candidate),
        )

    def gate(self, loop: Path, incumbent: Path, candidate: Path) -> None:
        """Runs `gate --loop LOOP --incumbent REC --candidate REC`."""

        run(
            "round",
            "gate",
            "--loop",
            loop,
            "--incumbent",
            incumbent,
            "--candidate",
            candidate,
        )

    def rounds_append(self, loop: Path) -> None:
        """Runs `rounds append --loop LOOP`."""

        run("round", "rounds", "append", "--loop", loop)

    def rounds_status(self, loop: Path) -> None:
        """Runs `rounds status --loop LOOP`."""

        run("round", "rounds", "status", "--loop", loop)

    def rounds_verify(self, loop: Path) -> None:
        """Runs `rounds verify --loop LOOP`."""

        run("round", "rounds", "verify", "--loop", loop)

    def tradeoff(self, loop: Path, candidate: Path) -> None:
        """Runs `tradeoff --loop LOOP --candidate REC`."""

        run("report", "tradeoff", "--loop", loop, "--candidate", candidate)

    def lock(self, loop: Path, operating_threshold: str) -> None:
        """Runs `lock --loop LOOP --operating-threshold V`."""

        run(
            "report",
            "lock",
            "--loop",
            loop,
            "--operating-threshold",
            operating_threshold,
        )

    def replay(self, loop: Path, sealed: Path, questions: Path) -> None:
        """Runs `replay --loop LOOP --sealed F --questions Q`."""

        run(
            "report",
            "replay",
            "--loop",
            loop,
            "--sealed",
            sealed,
            "--questions",
            questions,
        )

    def curve(self, loop: Path, replay: Path | None = None) -> None:
        """Runs `curve --loop LOOP [--replay F]`."""

        run("report", "curve", "--loop", loop, *given("--replay", replay))


# The steps through the tree: a refusal is a SystemExit whose one line opens with the leaf's path. Built from Tree, so it sits below it rather than in the block after the imports.
TREE = Play(Tree(), SystemExit, lambda step: f"audit tune {PHASE_OF[step]} {step}: ")


def given_files(folder: Path) -> dict[str, Path]:
    """One empty file per name in GIVEN under the folder, by stem."""

    folder.mkdir()
    files = {}
    for name in GIVEN:
        path = folder / name
        path.touch()
        files[path.stem] = path

    return files


def shapes(root: Path, f: dict[str, Path]) -> dict[str, Shape]:
    """Every argv line the operator's runner emits, by a label, over the files given, each with the step it reaches and the keywords it reaches it with.

    The lines are the data thread's verbatim but for the paths and the prefix, with the loop's
    `tune` spelled `select`; a flag the line leaves out reaches its step at the leaf's default.
    """

    loop = ["--loop", str(f["loop"])]
    pair = [f"random={f['random']}", f"keyword={f['keyword']}"]
    haiku = ["haiku", *pair]
    carbon = ["carbon", *pair]
    refused = [f"haiku={f['refused']}", f"carbon={f['refused']}"]
    templates = [f"{name}={f[name]}" for name in ("proposer", "trimmer", "merger")]
    locks = [
        "locks",
        "--root",
        str(root),
        "--baseline",
        str(f["baseline"]),
        "--tune",
        *pair,
    ]
    locks_keywords = {"root": root.resolve(), "baseline": f["baseline"], "tune": pair}

    return {
        "locks": Shape(
            "locks",
            [*locks, "--shadow", *haiku],
            {**locks_keywords, "shadow": [haiku], "shadow_refused": []},
        ),
        "locks, the route refused": Shape(
            "locks",
            [*locks, *repeated("--shadow-refused", refused)],
            {**locks_keywords, "shadow": [], "shadow_refused": refused},
        ),
        "round0": Shape(
            "round0",
            [
                "round0",
                "--root",
                str(root),
                "--baseline",
                str(f["baseline"]),
                "--val",
                str(f["val"]),
                "--sealed-units",
                str(f["sealed-units"]),
                *repeated("--template", templates),
            ],
            {
                "root": root.resolve(),
                "baseline": f["baseline"],
                "val": f["val"],
                "sealed_units": f["sealed-units"],
                "template": templates,
            },
        ),
        "shadow": Shape(
            "shadow",
            ["shadow", *loop, "--shadow", *haiku, "--shadow", *carbon],
            {"loop": f["loop"], "shadow": [haiku, carbon]},
        ),
        "selftest": Shape(
            "selftest",
            ["selftest", *loop, "--val", str(f["val"])],
            {"loop": f["loop"], "val": f["val"], "amount": "0.3"},
        ),
        "brief": Shape(
            "brief",
            [
                "brief",
                *loop,
                "--incumbent",
                str(f["incumbent"]),
                "--salt-file",
                str(f["salt"]),
                "--questions",
                str(f["questions"]),
            ],
            {
                "loop": f["loop"],
                "incumbent": f["incumbent"],
                "salt_file": f["salt"],
                "questions": f["questions"],
                "threshold": "0.5",
            },
        ),
        "validate": Shape(
            "validate",
            [
                "validate",
                *loop,
                "--baseline",
                str(f["baseline"]),
                "--candidate",
                str(f["candidate"]),
                "--tags",
                str(f["tags"]),
            ],
            {
                "loop": f["loop"],
                "baseline": f["baseline"],
                "candidate": f["candidate"],
                "tags": f["tags"],
            },
        ),
        "select": Shape(
            "select",
            [
                "select",
                *loop,
                "--incumbent",
                str(f["incumbent"]),
                "--candidate",
                str(f["candidate"]),
                "--candidate",
                str(f["other"]),
            ],
            {
                "loop": f["loop"],
                "incumbent": f["incumbent"],
                "candidate": [f["candidate"], f["other"]],
            },
        ),
        "gate": Shape(
            "gate",
            [
                "gate",
                *loop,
                "--incumbent",
                str(f["incumbent"]),
                "--candidate",
                str(f["candidate"]),
            ],
            {
                "loop": f["loop"],
                "incumbent": f["incumbent"],
                "candidate": f["candidate"],
            },
        ),
        "rounds append": Shape(
            "rounds append", ["rounds", "append", *loop], {"loop": f["loop"]}
        ),
        "rounds status": Shape(
            "rounds status", ["rounds", "status", *loop], {"loop": f["loop"]}
        ),
        "rounds verify": Shape(
            "rounds verify", ["rounds", "verify", *loop], {"loop": f["loop"]}
        ),
        "tradeoff": Shape(
            "tradeoff",
            ["tradeoff", *loop, "--candidate", str(f["candidate"])],
            {"loop": f["loop"], "candidate": f["candidate"]},
        ),
        "lock": Shape(
            "lock",
            ["lock", *loop, "--operating-threshold", "0.5"],
            {"loop": f["loop"], "operating_threshold": "0.5"},
        ),
        "replay": Shape(
            "replay",
            [
                "replay",
                *loop,
                "--sealed",
                str(f["sealed"]),
                "--questions",
                str(f["questions"]),
            ],
            {"loop": f["loop"], "sealed": f["sealed"], "questions": f["questions"]},
        ),
        "curve": Shape("curve", ["curve", *loop], {"loop": f["loop"], "replay": None}),
        "curve, with the replay": Shape(
            "curve",
            ["curve", *loop, "--replay", str(f["replay"])],
            {"loop": f["loop"], "replay": f["replay"]},
        ),
    }


def help_of(capsys: pytest.CaptureFixture[str], *node: str) -> str:
    """The node's --help, printed to stdout with exit 0."""

    with pytest.raises(SystemExit) as left:
        build_parser().parse_args([*node, "--help"])
    assert left.value.code == 0

    return capsys.readouterr().out


def listed(text: str) -> list[str]:
    """The actions a node's help lists on their own line, in order."""

    found = re.search(r"^\s+\{([^}]+)\}$", text, re.MULTILINE)
    assert found is not None

    return found.group(1).split(",")


def test_the_help_at_each_node_lists_its_actions_and_no_others(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every node's help lists its own actions and no others.

    The audit node's actions end with run, report and tune, tune registered after report; tune
    lists its three phases; each phase exactly its leaves in the loop's order, eight at most and
    none under two phases; rounds its three; and `audit tune` alone is a usage error, exit 2 with
    its usage, as any node without its action.
    """

    assert listed(help_of(capsys, "audit"))[-3:] == ["run", "report", "tune"]
    assert listed(help_of(capsys, "audit", "tune")) == list(LEAVES)
    assert {
        phase: listed(help_of(capsys, "audit", "tune", phase)) for phase in LEAVES
    } == LEAVES
    assert listed(help_of(capsys, "audit", "tune", "round", "rounds")) == [
        "append",
        "status",
        "verify",
    ]
    names = [leaf for leaves in LEAVES.values() for leaf in leaves]
    assert len(set(names)) == len(names)
    assert max(len(leaves) for leaves in LEAVES.values()) <= 8

    with pytest.raises(SystemExit) as left:
        build_parser().parse_args(["audit", "tune"])
    assert left.value.code == 2
    assert capsys.readouterr().err.startswith("usage: thirdviewbench audit tune ")


def test_no_help_page_of_the_audit_speaks_of_a_section_or_a_view(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With one view and one section left, the help pages of audit run, audit report and every node and leaf of the tune tree name neither word."""

    nodes = [["audit", "run"], ["audit", "report"], ["audit", "tune"]]
    for phase, leaves in LEAVES.items():
        nodes.append(["audit", "tune", phase])
        nodes.extend(["audit", "tune", phase, leaf] for leaf in leaves)
    nodes.extend(
        ["audit", "tune", "round", "rounds", leaf]
        for leaf in ("append", "status", "verify")
    )

    pages = {" ".join(node): help_of(capsys, *node) for node in nodes}

    for name, page in pages.items():
        words = re.findall(r"\b(?:sections?|views?)\b", page)
        assert words == [], (name, words)


@pytest.mark.parametrize("label", LABELS)
def test_every_argv_shape_reaches_its_step_with_the_flags_as_its_keywords(
    label: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each argv line reaches its step once, with the keywords the function takes.

    A flag renamed, a dest misspelled, a value re-typed or a default dropped between the
    operator's argv and the library's keywords would drift silently; --root arrives resolved by
    the output guard and every other path as typed.
    """

    lines = shapes(tmp_path, given_files(tmp_path / "given"))
    assert tuple(lines) == LABELS
    shape = lines[label]
    reached = []
    monkeypatch.setattr(
        MODULE_OF[PHASE_OF[shape.step]],
        shape.step.replace(" ", "_"),
        lambda **keywords: reached.append(keywords),
    )

    run(PHASE_OF[shape.step], *shape.argv)

    assert reached == [shape.keywords]


@pytest.mark.parametrize("raised", [ValueError, OSError])
@pytest.mark.parametrize("label", LABELS)
def test_a_refusal_from_the_library_is_one_line_under_the_leaf_and_exit_1(
    label: str,
    raised: type[Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal from the library ends the leaf as one line under its path, the step said once.

    A ValueError raised under the library's own `<step>: ` prefix ends as `audit tune <phase>
    <step>: <reason>`; an OSError a library raised with no errno ends as the step and the
    error's class, its text never said, since a library's words may carry a path: a SystemExit
    whose code is that line, which the interpreter prints to stderr and exits 1 on.
    """

    shape = shapes(tmp_path, given_files(tmp_path / "given"))[label]
    reason = "the reason the library gives"
    message = f"{shape.step}: {reason}" if raised is ValueError else reason

    def refusing(**_keywords: object) -> None:
        raise raised(message)

    monkeypatch.setattr(
        MODULE_OF[PHASE_OF[shape.step]], shape.step.replace(" ", "_"), refusing
    )

    with pytest.raises(SystemExit) as left:
        run(PHASE_OF[shape.step], *shape.argv)

    said = reason if raised is ValueError else "OSError"
    assert left.value.code == f"audit tune {PHASE_OF[shape.step]} {shape.step}: {said}"


def test_a_root_git_would_track_is_refused_in_the_guards_words_before_any_read(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--root under a checkout's tracked tree is refused by the output guard at parse time on both leaves that take it, exit 2, the flag and the kind on the last stderr line, never the path."""

    files = given_files(tmp_path / "given")
    for label in ("locks", "round0"):
        shape = shapes(checkout / "src" / "loop", files)[label]
        with pytest.raises(SystemExit) as left:
            run("prepare", *shape.argv)
        assert left.value.code == 2

        err = capsys.readouterr().err
        assert err.splitlines()[-1] == (
            f"thirdviewbench audit tune prepare {shape.step}: error: argument --root: {TRACKED}"
        )
        assert str(checkout) not in err


def test_a_missing_file_is_refused_by_argparse_and_a_loop_outside_its_shape_by_the_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing file is argparse's usage error; a loop record outside its shape is the library's one line.

    A file flag naming nothing is refused by the repository's file type before any read, exit 2
    in argparse's line; a loop record that opens as JSON but is no loop is refused by the library
    under the leaf, exit 1, the path the library names and the place in it.
    """

    files = given_files(tmp_path / "given")
    missing = tmp_path / "given" / "missing.json"
    with pytest.raises(SystemExit) as left:
        run("round", "rounds", "status", "--loop", missing)
    assert left.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "thirdviewbench audit tune round rounds status: error: argument --loop: not a file"
    )

    files["loop"].write_text(json.dumps({"id": SENTENCE}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as left:
        run("round", "rounds", "status", "--loop", files["loop"])
    line = left.value.code
    assert isinstance(line, str)
    assert "\n" not in line
    assert line.startswith("audit tune round rounds status: loop.json: id: ")
    assert SENTENCE not in line


def test_a_reason_over_several_lines_is_said_on_one_without_a_records_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contract's refusal is said as the model, the field and its message on the one line; any other reason over several lines joins them with "; ".

    The refusal's report renders as a line per field with the input echoed and a documentation
    line; what would drift silently is a refusal carrying a record's text to stderr, several lines
    down.
    """

    shape = shapes(tmp_path, given_files(tmp_path / "given"))["select"]

    def made(**_keywords: object) -> None:
        try:
            Amount(amount=0)
        except ValueError as report:
            raise ValueError(f"select: {report}") from report

    monkeypatch.setattr(round_cli, "select", made)
    with pytest.raises(SystemExit) as left:
        run("round", *shape.argv)
    assert left.value.code == (
        "audit tune round select: Amount: amount: Input should be greater than 0"
    )

    def spread(**_keywords: object) -> None:
        raise ValueError(
            "select: the first line\n  the second line\n\nthe third line\n"
        )

    monkeypatch.setattr(round_cli, "select", spread)
    with pytest.raises(SystemExit) as left:
        run("round", *shape.argv)
    assert left.value.code == (
        "audit tune round select: the first line; the second line; the third line"
    )


def test_a_value_a_record_refuses_at_its_making_is_one_line_through_the_tree(
    tmp_path: Path,
) -> None:
    """A bound the flag parse lets through and the record refuses ends as one line naming the model and the field.

    Two such bounds, a number and a string's length: `--amount 0` on selftest and `--shadow ''`
    on locks, each exit 1, no input echoed and no documentation line.
    """

    built, loop_root, loop = round_zero(TREE, tmp_path / "work")
    with pytest.raises(SystemExit) as left:
        TREE.steps.selftest(loop=loop, val=built["runs"]["baseline"]["val"], amount="0")
    line = left.value.code
    assert isinstance(line, str)
    assert "\n" not in line
    assert line.startswith("audit tune prepare selftest: SelfTest: amount: ")
    assert "input_value" not in line
    assert "errors.pydantic.dev" not in line

    unnamed = ["", *pair(built["shadows"]["haiku"])]
    with pytest.raises(SystemExit) as left:
        TREE.steps.locks(
            **{**locks_kwargs(loop_root.with_name("other"), built), "shadow": [unnamed]}
        )
    line = left.value.code
    assert isinstance(line, str)
    assert "\n" not in line
    assert line.startswith("audit tune prepare locks: ShadowModel: name: ")
    assert "input_value" not in line
    assert "errors.pydantic.dev" not in line


def test_rounds_status_and_verify_print_through_the_tree_what_the_functions_print(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The log's two readers print to stdout through the tree what the functions print, byte for byte, nothing on stderr: the tree adds no line of its own."""

    _, _, loop = round_zero(TREE, tmp_path / "work")
    # What the locks and Round 0 printed on the way is not the readers' output.
    capsys.readouterr()

    TREE.steps.rounds_status(loop=loop)
    through_tree = capsys.readouterr()
    commands.rounds_status(loop=loop)
    direct = capsys.readouterr()
    assert through_tree == direct
    assert through_tree.out != ""
    assert through_tree.err == ""

    TREE.steps.rounds_verify(loop=loop)
    through_tree = capsys.readouterr()
    commands.rounds_verify(loop=loop)
    assert through_tree == capsys.readouterr()
    assert through_tree.err == ""


def test_the_loop_end_to_end_through_the_tree_writes_what_the_functions_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole loop through the tree leaves the bytes the functions leave, record for record.

    The loop plays through the tree as it plays through the functions, every refusal one line
    under its leaf, and, the clock stopped, the same bytes sit at every record path under the
    loop's root: the tree changes nothing on the way to the library.
    """

    monkeypatch.setattr(util, "datetime", Frozen)
    root = tmp_path / "work"
    loop_end_to_end(TREE, root)
    through_tree = records_under(root / "loop")

    shutil.rmtree(root / "loop")
    shutil.rmtree(root / "out")
    loop_end_to_end(FUNCTIONS, root)

    assert {"loop.json", "lock.json", "replay.json", "rounds.jsonl"} <= set(
        through_tree
    )
    assert through_tree == records_under(root / "loop")


def test_the_loops_edges_refuse_what_does_not_belong_through_the_tree(
    tmp_path: Path,
) -> None:
    """Each edge is refused by file through the tree, one line under the leaf.

    A Runs record listing no find run, one listing more runs than the baseline's Val list holds,
    Val runs under another file, and the Round-0 runs in another order.
    """

    edges_refuse_what_does_not_belong(TREE, tmp_path / "work")


def test_round_zero_refuses_what_does_not_belong_through_the_tree(
    tmp_path: Path,
) -> None:
    """A Val Runs record on the sealed units file, a root under a held-out path, a units file given as a template, and two Tune strata on one units file are each refused by file or by bytes, one line under the leaf."""

    round_zero_refuses_what_does_not_belong(TREE, tmp_path / "work")


def test_the_loop_with_the_shadow_left_to_later_through_the_tree(
    tmp_path: Path,
) -> None:
    """Locks on refusals alone choose no shadow model, round 1 selects without one, and the shadow leaf chooses carbon once from the pinned Tune runs."""

    loop_with_the_shadow_left_to_later(TREE, tmp_path / "work")


def test_round_zero_reads_the_find_overall_as_the_run_declares_it_through_the_tree(
    tmp_path: Path,
) -> None:
    """The baseline's Val AP_overall on find is the average precision of the object question's reply probability over the listed units, through the round0 leaf."""

    round_zero_reads_the_find_overall_as_the_run_declares_it(TREE, tmp_path / "work")

"""The scoring's reading of a run folder: the votes joined to the scored cells through the runner's own records, over the set the composer writes under the session's root, and every refusal by place and kind with no path or reply on the line."""

import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from helpers.code import CODE
from helpers.score import (
    FACT_HASH,
    JUDGES,
    MODEL_A,
    MODEL_B,
    NUDGE_SHA256,
    REASONING,
    SAMPLING,
    TRAJECTORIES,
    TWO_QUERIES,
    compose,
)

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.run import Cell
from thirdviewbench.profile.graders.run import VOTES_FILE
from thirdviewbench.run.replay.store import (
    CELLS_FILE,
    CONTEXTS_FOLDER,
    GENERATIONS_FOLDER,
    PLAN_FILE,
    generation_key,
)
from thirdviewbench.score.read import Panel, read_run
from thirdviewbench.score.util import ScoreError

PANEL = Panel(JUDGES, ("image",))

# A text that must reach no line: a reply planted into a generation, whose hash alone the reader works with.
MARKER = "quartz-lantern"

# A change to a copied run folder, by its path.
Mutation = Callable[[Path], None]


def given(folder: Path) -> GivenFolder:
    """The run as --runs would give it, by the folder's name under a runs folder."""

    return GivenFolder(Given(f"runs/{folder.name}"), folder)


def copied(tmp_path: Path, source: Path) -> Path:
    """A copy of a composed run folder under tmp_path, for a test that changes one file."""

    folder = tmp_path / "runs" / source.name
    shutil.copytree(source, folder)

    return folder


def vote_lines(folder: Path) -> list[dict[str, object]]:
    """votes.jsonl under the run, one document per line."""

    text = (folder / VOTES_FILE).read_text(encoding="utf-8")

    return [json.loads(line) for line in text.splitlines()]


def write_votes(folder: Path, lines: Sequence[dict[str, object] | str]) -> None:
    """votes.jsonl under the run from the documents, a str line written as it is."""

    written = [
        line if isinstance(line, str) else json.dumps(line, separators=(",", ":"))
        for line in lines
    ]
    (folder / VOTES_FILE).write_text(
        "".join(f"{line}\n" for line in written), encoding="utf-8"
    )


def first_cell(folder: Path) -> Cell:
    """The first cell of cells.jsonl under the run."""

    first = (folder / CELLS_FILE).read_text(encoding="utf-8").splitlines()[0]

    return Cell.model_validate_json(first)


def test_a_run_reads_into_cells_with_every_judges_votes_in_the_panels_order(
    score_runs: Path,
) -> None:
    """The join holds the composer's letters: the even-split cell's three judges in panel order, the over-compressed cell's failing question, the no-answer cells with no vote, and model B's cells beside model A's over the same contexts."""

    run = read_run(given(score_runs / "agentic-named"), PANEL)

    assert (run.plan.setting, run.plan.rule.name) == ("agentic", "example/named")
    assert run.models == (MODEL_A, MODEL_B)
    assert set(run.judged) == {(MODEL_A, "image"), (MODEL_B, "image")}
    cells = run.judged[MODEL_A, "image"]
    assert [cell.line for cell in cells] == list(range(1, 19))
    assert [
        (cell.cell.position.session_sha256, cell.cell.position.distance)
        for cell in cells[:7]
    ] == [
        (TRAJECTORIES[0], 0),
        (TRAJECTORIES[0], 8_000),
        (TRAJECTORIES[0], 32_000),
        (TRAJECTORIES[0], 128_000),
        (TRAJECTORIES[0], 400_000),
        (TRAJECTORIES[0], 900_000),
        (TRAJECTORIES[1], 0),
    ]
    even = cells[8]
    assert (
        even.cell.position.session_sha256,
        even.cell.position.distance,
        even.measured,
    ) == (
        TRAJECTORIES[1],
        32_000,
        32_000,
    )
    assert even.skim == (
        ("sample", "sample"),
        ("baseline", "baseline"),
        ("sample", "baseline"),
    )
    assert [sorted(answers) for answers in even.facts] == [
        [
            (0, FACT_HASH, "placed"),
            (0, FACT_HASH, "present"),
            (0, FACT_HASH, "reachable"),
        ]
    ] * 3
    over = cells[9]
    assert [answers[0, FACT_HASH, "placed"] for answers in over.facts] == [
        0.1,
        0.3,
        0.9,
    ]
    assert [answers[0, FACT_HASH, "present"] for answers in over.facts] == [
        0.9,
        0.9,
        0.9,
    ]
    assert [(cell.answered, cell.skim, cell.facts) for cell in cells[16:]] == [
        (False, (), ()),
        (False, (), ()),
    ]
    assert all(cell.answered for cell in cells[:16])
    assert [cell.answered for cell in run.judged[MODEL_B, "image"]] == [True] * 18


def test_a_measured_distance_off_its_aimed_one_is_read_from_the_stored_context(
    score_runs: Path,
) -> None:
    """The context record alone knows what the run measured: the M cell of the rules run aims at 32k and measured 80k, for both models, which share the context."""

    run = read_run(given(score_runs / "agentic-rules"), PANEL)

    for model in (MODEL_A, MODEL_B):
        cell = run.judged[model, "image"][14]
        assert (cell.cell.position.session_sha256, cell.cell.position.distance) == (
            TRAJECTORIES[2],
            32_000,
        )
        assert cell.measured == 80_000
    assert [cell.measured for cell in run.judged[MODEL_A, "image"][:6]] == [
        0,
        8_000,
        32_000,
        128_000,
        400_000,
        900_000,
    ]


def test_a_second_modality_named_is_read_from_the_same_file(tmp_path: Path) -> None:
    """A votes file holding both modalities serves both blocks when both are named, each judged apart; under one name alone the other's votes are refused by line, below."""

    compose(tmp_path, ("image", "text"))

    run = read_run(given(tmp_path / "agentic-named"), Panel(JUDGES, ("image", "text")))

    assert set(run.judged) == {
        (model, modality)
        for model in (MODEL_A, MODEL_B)
        for modality in ("image", "text")
    }
    assert [cell.skim for cell in run.judged[MODEL_A, "text"]] == [
        cell.skim for cell in run.judged[MODEL_A, "image"]
    ]


def test_two_queries_over_one_reply_text_are_told_apart_by_the_query(
    tmp_path: Path,
) -> None:
    """Three trajectories with a query each over one reply text per model and distance: every cell is judged from its own votes, by the query the vote names and the stored context ends with; no trajectory's wins stand in for another's."""

    compose(tmp_path, variant=TWO_QUERIES)

    run = read_run(given(tmp_path / "agentic-named"), PANEL)
    cells = run.judged[MODEL_A, "image"]

    assert [cell.answered for cell in cells] == [True] * 16 + [False, False]
    assert cells[2].skim == (("sample", "sample"),) * 3
    assert cells[8].skim == (
        ("sample", "sample"),
        ("baseline", "baseline"),
        ("sample", "baseline"),
    )
    assert [answers[0, FACT_HASH, "placed"] for answers in cells[9].facts] == [
        0.1,
        0.3,
        0.9,
    ]
    assert [answers[0, FACT_HASH, "placed"] for answers in cells[3].facts] == [
        0.9,
        0.9,
        0.9,
    ]


def remove(name: str) -> Mutation:
    """The file `name` under the run removed."""

    return lambda folder: (folder / name).unlink()


def first_vote(change: Callable[[dict[str, object]], None]) -> Mutation:
    """The first vote line changed in place by `change`."""

    def mutate(folder: Path) -> None:
        lines = vote_lines(folder)
        change(lines[0])
        write_votes(folder, lines)

    return mutate


def vote_at(index: int, change: Callable[[dict[str, object]], None]) -> Mutation:
    """The vote at `index`, from zero, changed in place by `change`."""

    def mutate(folder: Path) -> None:
        lines = vote_lines(folder)
        change(lines[index])
        write_votes(folder, lines)

    return mutate


def without_votes(*indexes: int) -> Mutation:
    """The votes at `indexes`, from zero, dropped."""

    def mutate(folder: Path) -> None:
        lines = vote_lines(folder)
        write_votes(
            folder, [line for index, line in enumerate(lines) if index not in indexes]
        )

    return mutate


def first_vote_again(folder: Path) -> None:
    """The first vote written again as the second line."""

    lines = vote_lines(folder)
    write_votes(folder, [lines[0], *lines])


def another_fact_at_the_index(folder: Path) -> None:
    """Judge 1's first facts vote written again under another fact's hash at the same index: another question, which judge 2 never answered."""

    lines = vote_lines(folder)
    again = json.loads(json.dumps(lines[2]))
    asked = again["asked"]
    assert isinstance(asked, dict)
    asked["fact_hash"] = "e" * 64
    write_votes(folder, [*lines[:3], again, *lines[3:]])


def unknown_query(vote: dict[str, object]) -> None:
    """The vote under a query no context of the run ends with."""

    asked = vote["asked"]
    assert isinstance(asked, dict)
    asked["query"] = "9" * 64


def first_line_no_json(folder: Path) -> None:
    """The first vote line replaced by text that is no JSON."""

    lines = vote_lines(folder)
    write_votes(folder, ["not json", *lines[1:]])


def as_text(vote: dict[str, object]) -> None:
    """The vote under the text modality, its settings gone as the contract wants."""

    vote["modality"] = "text"
    vote["settings_hash"] = None


def another_class(vote: dict[str, object]) -> None:
    """The winner vote under an offer of a fourth class, which it chose."""

    vote["offered"] = ["A", "B", "neither"]
    vote["answer"] = {
        "type": "choice",
        "choice": "neither",
        "probabilities": {"A": 0.1, "B": 0.1, "neither": 0.8},
        "confidence": None,
    }


def as_choice(vote: dict[str, object]) -> None:
    """The facts vote answered with a class under a yes-or-no offer."""

    vote["offered"] = ["yes", "no"]
    vote["answer"] = {
        "type": "choice",
        "choice": "yes",
        "probabilities": {"yes": 0.9, "no": 0.1},
        "confidence": None,
    }


def generation_gone(folder: Path) -> None:
    """Model A's generation over the first cell's context removed."""

    key = generation_key(
        first_cell(folder).context,
        MODEL_A,
        SAMPLING,
        CODE,
        REASONING,
        NUDGE_SHA256,
        mode="replay",
    )
    (folder / GENERATIONS_FOLDER / f"{key}.json").unlink()


def context_gone(folder: Path) -> None:
    """The first cell's context record removed."""

    (folder / CONTEXTS_FOLDER / f"{first_cell(folder).context}.json").unlink()


def no_system_cell(folder: Path) -> None:
    """Every cell moved to the first user turn, so none is on the scored placement."""

    lines = (folder / CELLS_FILE).read_text(encoding="utf-8").splitlines()
    moved = [
        line.replace('"placement":"system"', '"placement":"first_user_turn"')
        for line in lines
    ]
    (folder / CELLS_FILE).write_text(
        "".join(f"{line}\n" for line in moved), encoding="utf-8"
    )


def planted_reply(folder: Path) -> None:
    """Model A's reply over the first cell replaced by the marker, so its hash matches no vote."""

    key = generation_key(
        first_cell(folder).context,
        MODEL_A,
        SAMPLING,
        CODE,
        REASONING,
        NUDGE_SHA256,
        mode="replay",
    )
    path = folder / GENERATIONS_FOLDER / f"{key}.json"
    generation = json.loads(path.read_text(encoding="utf-8"))
    generation["reply"] = MARKER
    path.write_text(json.dumps(generation), encoding="utf-8")


def set_key(name: str, value: object) -> Callable[[dict[str, object]], None]:
    """A vote's key set to the value."""

    def change(vote: dict[str, object]) -> None:
        vote[name] = value

    return change


@pytest.mark.parametrize(
    ("mutation", "line"),
    [
        (remove(VOTES_FILE), "votes.jsonl: missing"),
        (remove(PLAN_FILE), "plan.json: missing"),
        (remove(CELLS_FILE), "cells.jsonl: missing"),
        (first_line_no_json, "votes.jsonl:1: json_invalid"),
        (first_vote(set_key("judge", "")), "votes.jsonl:1: judge: string_too_short"),
        (first_vote(as_text), "votes.jsonl:1: modality: not named by --modality"),
        (
            first_vote(set_key("judge", "judge-9")),
            "votes.jsonl:1: judge: not named by --judges",
        ),
        (
            first_vote(set_key("profile_hash", "9" * 64)),
            "votes.jsonl:1: profile_hash: not the run's rule",
        ),
        (first_vote_again, "votes.jsonl:2: asks the question of line 1 again"),
        (
            first_vote(unknown_query),
            "votes.jsonl:1: asked.query: names no query of the run",
        ),
        (
            another_fact_at_the_index,
            "cells.jsonl:1: judge 2 of --judges: other facts questions than judge 1's under image",
        ),
        (
            first_vote(set_key("answer", {"type": "refusal"})),
            "votes.jsonl:1: answer: no class where the pass line reads one",
        ),
        (
            first_vote(another_class),
            "votes.jsonl:1: answer: a class outside A, B and tie",
        ),
        (
            vote_at(2, as_choice),
            "votes.jsonl:3: answer: no probability where the pass line reads one",
        ),
        (
            without_votes(0),
            "cells.jsonl:1: judge 1 of --judges: no winner vote with the sample as reply A under image",
        ),
        (
            without_votes(6),
            "cells.jsonl:1: judge 2 of --judges: no winner vote with the sample as reply B under image",
        ),
        (
            without_votes(2, 3, 4),
            "cells.jsonl:1: judge 1 of --judges: no facts vote under image",
        ),
        (
            without_votes(3),
            "cells.jsonl:1: judge 2 of --judges: other facts questions than judge 1's under image",
        ),
        (generation_gone, f"{GENERATIONS_FOLDER}/"),
        (context_gone, f"{CONTEXTS_FOLDER}/"),
        (
            no_system_cell,
            "cells.jsonl: no cell on the system placement in the short form",
        ),
    ],
    ids=[
        "votes-missing",
        "plan-missing",
        "cells-missing",
        "vote-no-json",
        "vote-outside-the-contract",
        "modality-not-named",
        "judge-not-named",
        "another-profile",
        "question-asked-again",
        "query-of-no-context",
        "another-fact-at-the-index",
        "refusal-answer",
        "class-outside-the-three",
        "class-on-a-facts-question",
        "winner-order-a-missing",
        "winner-order-b-missing",
        "facts-missing",
        "facts-questions-differ",
        "generation-missing",
        "context-missing",
        "no-scored-cell",
    ],
)
def test_a_run_outside_what_the_scoring_takes_is_refused_by_place_and_kind(
    tmp_path: Path, score_runs: Path, mutation: Mutation, line: str
) -> None:
    """Each refusal names the run as given, the file, the line or the cell's line and the judge's place among --judges, and a kind: never a path, a reply or a stored value."""

    folder = copied(tmp_path, score_runs / "agentic-named")
    mutation(folder)

    with pytest.raises(ScoreError) as refused:
        read_run(given(folder), PANEL)

    assert str(refused.value).startswith(f"runs/agentic-named: {line}")
    assert str(tmp_path) not in str(refused.value)


def test_a_missing_generation_and_context_are_named_by_their_hash_and_the_kind(
    tmp_path: Path, score_runs: Path
) -> None:
    """The hash is the file's name and a figure, so the line carries it with the folder and the kind, never the resolved path."""

    folder = copied(tmp_path, score_runs / "agentic-named")
    cell = first_cell(folder)
    key = generation_key(
        cell.context, MODEL_A, SAMPLING, CODE, REASONING, NUDGE_SHA256, mode="replay"
    )
    generation_gone(folder)

    with pytest.raises(
        ScoreError, match=f"^runs/agentic-named: {GENERATIONS_FOLDER}/{key}: missing$"
    ):
        read_run(given(folder), PANEL)

    folder = copied(tmp_path / "again", score_runs / "agentic-named")
    context_gone(folder)

    with pytest.raises(
        ScoreError,
        match=f"^runs/agentic-named: {CONTEXTS_FOLDER}/{cell.context}: missing$",
    ):
        read_run(given(folder), PANEL)


def test_a_reply_reaches_no_refusal_line(tmp_path: Path, score_runs: Path) -> None:
    """A reply the votes do not match is said by the cell and the judge, never by its text: the reader works with the reply's hash alone."""

    folder = copied(tmp_path, score_runs / "agentic-named")
    planted_reply(folder)

    with pytest.raises(ScoreError) as refused:
        read_run(given(folder), PANEL)

    assert str(refused.value) == (
        "runs/agentic-named: cells.jsonl:1: judge 1 of --judges: no winner vote with the sample as reply A under image"
    )
    assert MARKER not in str(refused.value)

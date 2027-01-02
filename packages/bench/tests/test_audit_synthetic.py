"""The synthetic set under tests/data/audit/synthetic: hand-written logs the sessions worker reads into the turns they were authored with, and the units file the audit's dry run takes against them.

The set's design is pinned too, the truths against the windows the worker builds, so an edit
that unbalances it or a truth no window bears out shows.
"""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from helpers.audit import DATA, FORBIDDEN_CLASSIFY, options

from thirdviewbench.contracts.audit import Plan
from thirdviewbench.contracts.sessions import SessionsRecord, SessionsRequest, Turn
from thirdviewbench.data.audit.run import Workers, plan
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.audit.walk.walk import grouped, reader_turns, reply_before
from thirdviewbench.workers import SCRIPTS, run_worker

SYNTHETIC = DATA / "synthetic"
LOGS = SYNTHETIC / "sessions"
UNITS = SYNTHETIC / "units.jsonl"

# The human turns of each log as authored: one session each, its asks, pushbacks and controls, the last unit's follow-up closing the log as the AI's open span after it.
TURNS = {
    "coding-phone.jsonl": 10,
    "coding-terminal.jsonl": 13,
    "data-queries.jsonl": 13,
    "operations-incident.jsonl": 13,
    "planning-quarter.jsonl": 11,
    "planning-rule.jsonl": 15,
    "writing-data-long.jsonl": 13,
    "writing-draft.jsonl": 13,
}

# The units as designed: the pushbacks, the controls, and the pushbacks naming more than one leaf.
POSITIVES = 46
CONTROLS = 6
MULTI_LEAF = 12

# The reader's object per unit: the reply for every pushback, the PR body of one control, nothing for the other five.
OBJECTS = {"reply": 46, "artifact": 1, "none": 5}

# What the AI's work after each turn did about it, for the pushbacks and the artifact control: the fix, part of it, an acknowledgement alone, or nothing.
FIXED_AFTER = {"yes": 27, "partial": 8, "ack": 7, "no": 5}

# How often each leaf is named across the pushbacks: every leaf several times, the restated rule a few.
LEAVES = {
    "too_long": 10,
    "wrong_device": 9,
    "point_last": 8,
    "unmarked_guess": 7,
    "said_twice": 5,
    "too_dense": 5,
    "hard_words": 4,
    "in_pieces": 4,
    "many_questions": 4,
    "restated_rule": 3,
}


def synthetic_turns(tmp_path: Path) -> list[Turn]:
    """Every log of the set read by the real sessions worker, fed as the walk feeds it, one request per log in name order."""

    requests = tmp_path / "requests.jsonl"
    requests.write_text(
        "".join(
            SessionsRequest(path=str(log)).model_dump_json() + "\n"
            for log in sorted(LOGS.glob("*.jsonl"))
        ),
        encoding="utf-8",
    )

    lines = run_worker(
        SCRIPTS / "sessions.mts",
        ["--log-format", "claude-code", str(requests)],
        [],
        SessionsRecord,
    )

    return [line.root for line in lines if isinstance(line.root, Turn)]


def test_the_sessions_worker_reads_every_synthetic_log_into_the_turns_it_was_authored_with(
    tmp_path: Path,
) -> None:
    """Every log reads into its authored turn count once the tools' results are folded into the turns around them, as the audit reads a session, and every unit is a turn of its session with a reply before it.

    A record edited so it stops being a turn, or a unit whose turn no longer follows a reply, would
    make the paid run refuse a unit the paths do not hold, or audit the wrong reply.
    """

    sessions = {
        session_id: reader_turns(gathered)
        for session_id, gathered in grouped(synthetic_turns(tmp_path)).items()
    }
    turns = [turn for held in sessions.values() for turn in held]
    by_turn = {(turn.session_id, turn.uuid): turn for turn in turns}
    units = read_units(UNITS).units

    placed = {}
    after = {}
    for unit in units:
        held = sessions.get(unit.session, [])
        index = next((i for i, turn in enumerate(held) if turn.uuid == unit.uuid), None)
        placed[(unit.session, unit.uuid)] = (
            index is not None and reply_before(held, index) is not None
        )
        if index is not None:
            after[(unit.session, unit.uuid)] = bool(held[index].ai_after)

    assert Counter(Path(turn.path).name for turn in turns) == Counter(TURNS)
    assert len(sessions) == len(TURNS)
    assert placed == {(unit.session, unit.uuid): True for unit in units}
    # The window after a unit holds the AI's work the fixed_after truth is about: empty for no truth but n-a, which no unit here carries.
    assert after == {
        (unit.session, unit.uuid): unit.choices.get("fixed_after") != "n-a"
        for unit in units
    }
    assert all(by_turn[(unit.session, unit.uuid)].ai_before for unit in units)


def test_the_units_file_holds_the_set_as_designed() -> None:
    """The set's balance is its value as a control: an edit that drops a leaf, a control, a two-leaf pushback, or an object or fixed_after class shows here, where the paid run would only report a thinner table.

    A truth at odds with its label or object shows here too, before any call.
    """

    units = read_units(UNITS).units

    assert Counter(unit.label for unit in units) == {
        "positive": POSITIVES,
        "negative": CONTROLS,
    }
    assert Counter(leaf for unit in units for leaf in unit.leaves) == LEAVES
    assert sum(len(unit.leaves) > 1 for unit in units) == MULTI_LEAF
    assert len({unit.session for unit in units}) == len(TURNS)
    assert Counter(unit.choices["object"] for unit in units) == OBJECTS
    assert (
        Counter(
            unit.choices["fixed_after"]
            for unit in units
            if "fixed_after" in unit.choices
        )
        == FIXED_AFTER
    )
    # The derived pushback: a unit is positive exactly when its object is the reply, and the fixed_after question is asked only of a unit whose object is something.
    assert all(
        (unit.label == "positive") == (unit.choices["object"] == "reply")
        for unit in units
    )
    assert all(
        ("fixed_after" in unit.choices) == (unit.choices["object"] != "none")
        for unit in units
    )


def test_the_audit_dry_run_takes_the_units_file_against_the_logs(
    tmp_path: Path,
) -> None:
    """The dry run reads the logs with the real sessions worker and checks every listed unit against them, sending nothing.

    The plan is the set's eight sessions, its turns, its units and one call per unit, so the paid
    run starts from a plan already known to hold.
    """

    workers = Workers(classify=FORBIDDEN_CLASSIFY)
    run = replace(
        options(tmp_path / "out", paths=(LOGS,), workers=workers),
        units=read_units(UNITS),
    )

    assert plan(run) == Plan(
        sessions=len(TURNS),
        done=0,
        selected=len(TURNS),
        turns=sum(TURNS.values()),
        units=POSITIVES + CONTROLS,
        grown=0,
        growth=0,
        gaps=POSITIVES + CONTROLS,
        calls=POSITIVES + CONTROLS,
    )

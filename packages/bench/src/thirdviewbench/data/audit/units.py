"""The units file: the turns under the reader's labels, read whole with the hash counts.json pins the file by, and held to the question set a run asks under, to the turns the paths hold, and in the report to the offer counts.json declares.

A unit off the turns the paths hold refuses a run and is counted by kind in the dry run's plan.
"""

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from thirdviewbench.contracts.audit import ListedUnits
from thirdviewbench.contracts.calibration import Unit, UnitReason
from thirdviewbench.contracts.location import place_among
from thirdviewbench.contracts.questions import FIX_AI, QuestionSection
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.sessions import Sha256
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.refused import FileRefusalError, why
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import regular_bytes


@dataclass(frozen=True)
class UnitsFile:
    """The units file read whole: its units in file order, each listed once, and the file's sha256."""

    units: list[Unit]
    sha256: Sha256

    def by_session(self) -> dict[str, set[str]]:
        """Per session id, the uuids listed."""

        by_session: dict[str, set[str]] = {}
        for unit in self.units:
            by_session.setdefault(unit.session, set()).add(unit.uuid)

        return by_session

    def listed(self) -> ListedUnits:
        """The file as counts.json records it."""

        return ListedUnits(sha256=self.sha256, count=len(self.units))


# The two kinds a listed unit is off the paths by: the closed words the plan line and the unit lines carry.
type OffKind = Literal[
    "the sessions worker refused the log", "the record's turn is not in the log"
]
LOG_REFUSED: OffKind = "the sessions worker refused the log"
TURN_MISSING: OffKind = "the record's turn is not in the log"


@dataclass(frozen=True)
class OffThePaths:
    """One way a listed unit is off the turns the paths hold: the kind the dry run counts it under, which chooses the words a run refuses it by."""

    kind: OffKind


# The two ways: no log under the paths holds the unit's session; the session is held and no copy of it has the uuid.
SESSION_OFF = OffThePaths(LOG_REFUSED)
UUID_OFF = OffThePaths(TURN_MISSING)

# The words a run refuses a unit by, per way's kind: a table of fixed words, which the census reads as such, where a str field of the way would read as a stored value.
REFUSAL_WORDS: Mapping[OffKind, str] = {
    LOG_REFUSED: "the session is not under the paths",
    TURN_MISSING: "the uuid is not in the session",
}


def read_units(path: Path) -> UnitsFile:
    """The units file at `path`, one unit per line, blank lines skipped.

    Raises:
        ValueError: the file cannot be read, a line is no JSON, among them a line of other bytes than UTF-8, or is outside the contract, or lists a unit a second time, each one line by the file's name, the line and the kind.
    """

    try:
        content = regular_bytes(path)
    except OSError as unread:
        refuse(FileRefusalError(f"{path.name}: {why(unread)}"))

    units: list[Unit] = []
    seen: set[tuple[str, str]] = set()
    for number, line in lines_of(content):
        try:
            document = loaded_json(line)
        except JsonLineError as error:
            refuse(FileRefusalError(f"{path.name}:{number}: {error}"))

        try:
            unit = validated(document, Unit)
        except RefusalError as error:
            refuse(FileRefusalError(f"{path.name}:{number}: {error}"))

        key = (unit.session, unit.uuid)
        if key in seen:
            raise FileRefusalError(f"{path.name}:{number}: lists a unit a second time")

        seen.add(key)
        units.append(unit)

    return UnitsFile(units, hashlib.sha256(content).hexdigest())


def off_the_paths(
    units: UnitsFile, turns: Collection[tuple[str, str]]
) -> list[tuple[Unit, OffThePaths]]:
    """The listed units off the turns the paths hold, in file order, each with its way: its session is not among the turns' sessions, or its uuid is not in that session."""

    sessions = {session for session, _ in turns}
    off = []
    for unit in units.units:
        if unit.session not in sessions:
            off.append((unit, SESSION_OFF))
        elif (unit.session, unit.uuid) not in turns:
            off.append((unit, UUID_OFF))

    return off


def refuse_off_the_paths(off: Sequence[tuple[Unit, OffThePaths]]) -> None:
    """Refuse the run when the units file names a turn the paths do not hold, every such unit named by its session id and uuid, figures both, and the words of its way's kind.

    Raises:
        ValueError: one line per unit, in file order.
    """

    if not off:
        return

    raise FileRefusalError(
        "\n".join(
            f"unit {unit.session} {unit.uuid}: {REFUSAL_WORDS[way.kind]}"
            for unit, way in off
        )
    )


def off_the_leaves(unit: Unit, find: QuestionSection) -> list[str]:
    """Why the unit's leaves are outside the find section's measured leaves, one reason per leaf outside them, each by the leaf's index, never its text, which is the file's own."""

    return [
        f"leaves.{index}: {UnitReason.LEAF_OFF_THE_SET}"
        for index, leaf in enumerate(unit.leaves)
        if leaf not in find.leaves
    ]


def choice_fault(
    name: str, value: str, classes: Collection[str] | None
) -> UnitReason | None:
    """Why one choice of a unit, given the classes its question offers, None for a question the set lacks, cannot be labelled: it names the fix question, no choice question, or a class never offered; None when the class is offered."""

    if name == FIX_AI:
        return UnitReason.CHOICE_IS_THE_BLOCK_QUESTION

    if classes is None:
        return UnitReason.CHOICE_OFF_THE_SET

    if value not in classes:
        return UnitReason.CLASS_OFF_THE_QUESTION

    return None


def choice_reason(unit: Unit, name: str, fault: UnitReason) -> str:
    """The fault of one choice as a line: the key's place among the unit's choices, never the key or the class, which are the file's own, then the reason."""

    return f"choices {place_among(unit.choices, name)}: {fault}"


def off_the_choices(unit: Unit, choices: Mapping[str, Collection[str]]) -> list[str]:
    """Why the unit's choices are outside the find call's labelable choice questions: one reason per choice naming the fix question, no choice question, or a class never offered, each by the key's place.

    `choices` is the classes per choice question, as the set declares them for the dry run or
    as counts.json carries them for the report.
    """

    reasons = []
    for name, value in unit.choices.items():
        fault = choice_fault(name, value, choices.get(name))
        if fault is not None:
            reasons.append(choice_reason(unit, name, fault))

    return reasons


def at_odds_with_the_overall(unit: Unit, find: QuestionSection) -> list[str]:
    """Why the unit's label disagrees with its class of the overall question, when the overall is read from a choice question the unit carries an offered class for: a positive names the class that means pushback, a negative another."""

    overall = find.overall
    value = unit.choices.get(overall.question)
    if overall.choice is None or value is None:
        return []

    if value not in find.choices.get(overall.question, {}):
        return []

    if (unit.label == "positive") == (value == overall.choice):
        return []

    reason = (
        f"labelled {unit.label} with a class at choices "
        f"{place_among(unit.choices, overall.question)} the set reads the other way"
    )

    return [reason]


def refuse_off_the_set(units: UnitsFile, find: QuestionSection) -> None:
    """Refuse the run when the units file labels what the set does not measure, every unit named.

    A leaf outside the measured leaves, a choice question the find section lacks or a class it
    never offers, or a label at odds with the class of the overall question.

    Raises:
        ValueError: one line per fault, in file order.
    """

    reasons = []
    for unit in units.units:
        faults = [
            *off_the_leaves(unit, find),
            *off_the_choices(unit, find.choices),
            *at_odds_with_the_overall(unit, find),
        ]
        reasons.extend(f"unit {unit.session} {unit.uuid}: {fault}" for fault in faults)

    if reasons:
        raise FileRefusalError("\n".join(reasons))

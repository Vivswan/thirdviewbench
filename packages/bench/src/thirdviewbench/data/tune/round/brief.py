"""The mechanical Val wall: the brief generator.

It renders the proposer's, the trimmer's and the merger's briefs from the templates the loop
pinned at Round 0, filled with Tune-side data alone: the incumbent's per-leaf error table under
anonymized session ids with their stratum, and the find section's accepted or rejected bits per prior
round. The bundle is a fresh folder that holds nothing from Val or the sealed set and names no
file outside itself.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Template as TextTemplate
from typing import Final, NamedTuple

from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import Place, field_place, member_place, refuse
from thirdviewbench.contracts.tune.brief import Bundle, ErrorEntry, ErrorRow, ErrorTable
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord
from thirdviewbench.contracts.tune.loop import Loop, TemplatePins, TunePrompts
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.contracts.tune.words import ERROR_TABLE_FILE, Verdict
from thirdviewbench.data.tune.constants import (
    QUESTION_SET_FORMAT,
    QUESTION_SET_SUFFIX,
    SECTIONS,
    SESSION_HASH_LENGTH,
    STRATA,
    TEMPLATES,
    VIEWS_OF,
    Section,
    Stratum,
    Template,
    View,
)
from thirdviewbench.data.tune.loop import (
    BUNDLE_FILE,
    require_same_files,
    templates_of,
)
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.util import (
    GivenPath,
    canonical,
    now,
    require_absent,
    require_tune_side,
    sha256_at,
    sha256_of_text,
    write_record,
)
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import PROMPTS_FOLDER, SetSource
from thirdviewbench.workers import ROOT

# The repository's templates file under prompts/, the three texts by template name: what a loop pins at Round 0 when the operator names it.
FILE: Final = "tune.yaml"
TEMPLATES_FILE: Final = ROOT / PROMPTS_FOLDER / FILE


def shipped() -> SetSource[TunePrompts]:
    """The repository's prompts/tune.yaml read whole, with the sha256 of its bytes.

    Raises:
        ValueError: the file is missing, refused by the loader or outside the contract, named by its place under the repository.
    """

    return question_sets.shipped(FILE, TunePrompts)


def pinned_texts(pins: TemplatePins, where: Place) -> dict[Template, str]:
    """Every template's text, read from the pinned templates file, never one under a Val or sealed folder, a refusal under `where`, the loop that pins it as the argument gave it.

    Raises:
        ValueError: the file is gone, its bytes no longer hash as pinned, it is outside the contract, or its path names Val or the sealed set.
    """

    given = GivenPath(field_place(where, "pins.templates"), Path(pins.templates.path))
    require_tune_side(given)
    require_same_files([pins.templates], "the templates file", where)
    texts = templates_of(given)

    return {name: getattr(texts, name) for name in TEMPLATES}


def anonymized(session: str, salt: str) -> str:
    """A session id as a proposer sees it: the sha256 of the salt and the id, cut short."""

    return sha256_of_text(salt + ":" + session)[:SESSION_HASH_LENGTH]


def error_row(
    view: View,
    question: str,
    readings: Mapping[Stratum, Reading],
    salt: str,
    threshold: float,
) -> ErrorRow:
    """One question of the find call over both strata: the positives, the units read yes against the labels, the positives read under the threshold, and the answers never read."""

    positives = 0
    false: list[ErrorEntry] = []
    missed: list[ErrorEntry] = []
    unanswered = 0
    for stratum in STRATA:
        reading = readings[stratum]
        truth = reading.truth[question]
        reached = reading.probability[question] >= threshold
        positives += int(truth.sum())
        unanswered += int((~reading.answered[question]).sum())
        for index in range(reading.units):
            entry = ErrorEntry(
                session=anonymized(reading.sessions[index], salt), stratum=stratum
            )
            if reached[index] and not truth[index]:
                false.append(entry)
            elif truth[index] and not reached[index]:
                missed.append(entry)

    return ErrorRow(
        view=view,
        question=question,
        positives=positives,
        false=false,
        missed=missed,
        unanswered=unanswered,
    )


def error_table(
    readings: Mapping[Stratum, Mapping[View, Reading]], salt: str, threshold: float
) -> ErrorTable:
    """The incumbent's error table on Tune: per question of the find call, the overall then the vocabulary's leaves, with the anonymized sessions issued per stratum.

    Raises:
        ValueError: a stratum is missing, or the strata read different calls.
    """

    missing = [stratum for stratum in STRATA if stratum not in readings]
    if missing:
        raise ValueError(
            f"no Tune_{', Tune_'.join(missing)} readings for the error table"
        )

    views = list(readings[STRATA[0]])
    if any(list(readings[stratum]) != views for stratum in STRATA):
        raise ValueError("the Tune strata read different views")

    rows = []
    for view in views:
        questions: tuple[Name, ...] = readings[STRATA[0]][view].questions
        rows.extend(
            error_row(
                view,
                question,
                {stratum: readings[stratum][view] for stratum in STRATA},
                salt,
                threshold,
            )
            for question in questions
        )

    issued = {
        stratum: sorted(
            {
                anonymized(session, salt)
                for reading in readings[stratum].values()
                for session in reading.sessions
            }
        )
        for stratum in STRATA
    }

    return ErrorTable(threshold=threshold, rows=rows, issued=issued)


def history_of(rounds: Sequence[RoundRecord]) -> dict[Section, list[Verdict]]:
    """The bare accepted or rejected bit of every round the find section played, in order, keyed by the find section."""

    history: dict[Section, list[Verdict]] = {section: [] for section in SECTIONS}
    for record in rounds:
        for section, played in record.sections.items():
            if played.outcome in ("accepted", "rejected"):
                history[section].append(played.outcome)

    return history


def entries_text(entries: Sequence[ErrorEntry]) -> str:
    """The entries as one line: each session with its stratum, or none."""

    if not entries:
        return "none"

    return ", ".join(f"{entry.session} ({entry.stratum})" for entry in entries)


def table_text(table: ErrorTable, section: Section, names: Sequence[str]) -> str:
    """The find section's rows of the error table as text a proposer reads: per question the counts, then the false and the missed sessions."""

    lines = [
        f"threshold {table.threshold:g}; sessions are anonymized, each tagged with its stratum"
    ]
    for number, row in enumerate(table.rows, 1):
        if row.view not in VIEWS_OF[section]:
            continue

        question = member_place(row.question, names, "question", number)
        lines.append("")
        lines.append(
            f"{row.view} {question}: positives {row.positives}, false "
            f"{len(row.false)}, missed {len(row.missed)}, unanswered {row.unanswered}"
        )
        lines.append(f"  false: {entries_text(row.false)}")
        lines.append(f"  missed: {entries_text(row.missed)}")

    return "\n".join(lines)


def history_text(history: Sequence[Verdict]) -> str:
    """The find section's history as one line: each prior round's bit, or none yet."""

    if not history:
        return "no prior round"

    return ", ".join(
        f"round {number} {verdict}" for number, verdict in enumerate(history, 1)
    )


def rendered(text: str, fields: Mapping[str, str], where: Place) -> str:
    """The template's text with every $field filled, a refusal by `where`, the loop as given and the template's role.

    Raises:
        ValueError: the template names a field the generator does not fill.
    """

    try:
        return TextTemplate(text).substitute(fields)
    except KeyError, ValueError:
        refuse(
            ValueError(
                f"{where}: the template names a field the generator does not fill"
            )
        )


def leaves_text(leaves: Sequence[str], names: Sequence[str]) -> str:
    """The loop's leaves as one line a proposer reads: each as the --questions file names it, or by its position among the leaves."""

    return ", ".join(
        member_place(leaf, names, "leaf", number)
        for number, leaf in enumerate(leaves, 1)
    )


def fields_of(
    section: Section,
    *,
    round_number: int,
    incumbent: str,
    table: ErrorTable,
    history: Sequence[Verdict],
    leaves: Sequence[str],
    names: Sequence[str],
) -> dict[str, str]:
    """Every field a template may name: nothing but Tune-side data, the loop's frozen leaves and its own numbers; the incumbent by its file's sha256 prefix, a figure, never its stored name."""

    return {
        "round": str(round_number),
        "section": section,
        "format": QUESTION_SET_FORMAT,
        "suffix": QUESTION_SET_SUFFIX,
        "incumbent": incumbent,
        "threshold": f"{table.threshold:g}",
        "leaves": leaves_text(leaves, names),
        "history": history_text(history),
        "error_table": table_text(table, section, names),
    }


def require_isolated(out: GivenPath, salt: GivenPath) -> None:
    """Refuse a bundle folder that names Val or the sealed set, that is already there, or a salt file inside it.

    Raises:
        ValueError: any of the three.
    """

    require_tune_side(out)
    require_absent(out, "the bundle folder")
    if salt.path.resolve().is_relative_to(out.path.resolve()):
        raise ValueError(
            f"{salt.where}: the salt sits inside the bundle folder, which a proposer reads"
        )


# How much of the incumbent file's sha256 a brief prints to name it: a prefix of the hash, a figure, never the file's stored name.
INCUMBENT_PREFIX = 12


class SectionBrief(NamedTuple):
    """What a section's briefs are rendered from beside the error table: the incumbent's file and the bits of the section's prior rounds."""

    incumbent: CandidateFile
    history: Sequence[Verdict]


def write_bundle(
    out: GivenPath,
    *,
    loop: Loop,
    round_number: int,
    salt: GivenPath,
    table: ErrorTable,
    sections: Mapping[Section, SectionBrief],
    where: Place,
    names: Sequence[str],
) -> Bundle:
    """The bundle written into the fresh folder `out`: the three briefs rendered from the loop's pinned templates, the error table, and the bundle record naming exactly the files written.

    Args:
        out: the bundle folder, created here, refused when already there.
        loop: the loop, for its id, its pins and its vocabulary's leaves.
        round_number: the round the bundle is written for.
        salt: where the salt was read from, outside the bundle.
        table: the incumbent's error table.
        sections: per section, the incumbent's file and the bits of its prior rounds.
        where: the loop record as the argument gave it, which a refusal of a pinned template names.
        names: the closed set of names the briefs print a stored question or leaf by, the --questions file's; any other prints by its position.

    Raises:
        ValueError: the bundle is not isolated, or a template moved or names an unknown field.
    """

    require_isolated(out, salt)
    texts = pinned_texts(loop.pins, where)
    folder = out.path
    folder.mkdir(parents=True, exist_ok=False)

    files: list[FileRecord] = []
    for section, (incumbent, history) in sections.items():
        fields = fields_of(
            section,
            round_number=round_number,
            incumbent=incumbent.sha256[:INCUMBENT_PREFIX],
            table=table,
            history=history,
            leaves=loop.vocabulary.leaves,
            names=names,
        )
        (folder / section).mkdir()
        for name, text in texts.items():
            written = GivenPath(
                field_place(out.where, f"{section}/{name}.md"),
                folder / section / f"{name}.md",
            )
            written.path.write_text(
                rendered(text, fields, field_place(where, f"pins.templates.{name}")),
                encoding="utf-8",
            )
            files.append(
                FileRecord(path=f"{section}/{name}.md", sha256=sha256_at(written))
            )

    write_record(folder / ERROR_TABLE_FILE, table)
    table_file = canonical(ERROR_TABLE_FILE, folder / ERROR_TABLE_FILE)
    files.append(FileRecord(path=ERROR_TABLE_FILE, sha256=sha256_at(table_file)))
    bundle = Bundle(
        loop=loop.id,
        written_at=now(),
        round=round_number,
        pins=loop.pins,
        threshold=table.threshold,
        history={section: list(brief.history) for section, brief in sections.items()},
        incumbents={section: brief.incumbent for section, brief in sections.items()},
        files=files,
    )
    write_record(folder / BUNDLE_FILE, bundle)

    return bundle

"""Why a session cannot be stored as its record has it: against the input's other records, the folder's files and tables and the tiers beside it, each a problem naming the record by its line."""

from thirdviewbench.contracts.build import Hold, Problem, TierFacts, facts_held
from thirdviewbench.contracts.root import Truncation
from thirdviewbench.contracts.store import TIER_FILE, TierFile
from thirdviewbench.data.build.build.records import Kept, first_per_source
from thirdviewbench.data.build.build.tier import (
    SURVEY_FIELDS,
    Held,
    Known,
    Tier,
    derived_in,
)
from thirdviewbench.data.build.folder.documents import license_bytes, source_document

# How a line says where a session's id already sits when it is under another source: a folder of the tier, or a line of the input.
UNDER_THE_FOLDER = "another source's folder"


# How a line names the stored row a record is held to, never by its values.
STORED_ROW = "the stored row"


def known_of(item: Kept) -> Known:
    """The record as its row will have it."""

    row = item.row

    return Known(
        session_sha256=row.session_sha256,
        source_id=row.source_id,
        raw_session_sha256=row.raw_session_sha256,
        repo_sha256=row.repo_sha256,
        session_model=row.session_model,
        domain=row.domain,
        task_kind=row.task_kind,
        language=row.language,
        derived=derived_in(row),
    )


def pick_repeated(item: Kept, picked: dict[tuple[str, str], Kept]) -> Problem | None:
    """Why the run the record was picked as cannot name its session in the input: an earlier record of its source, entered in `picked` by source and run, was picked as the same run under another session.

    None for a record from no pick, the first of its source under its run, or one repeating its
    own session. The run's id stays unsaid; the earlier record is named by its line.
    """

    run = item.row.raw_session_sha256
    if run is None:
        return None

    first = picked.setdefault((item.source, run), item)
    if first is item or first.session_sha256 == item.session_sha256:
        return None

    return item.problem(
        "index_disagrees",
        f"line {first.line} holds this raw session hash as another session",
    )


def agreement_problems(kept: list[Kept]) -> list[Problem]:
    """One line per disagreement of a record with an earlier one of the input: its key again, its raw session hash under another session of its source, other source facts under one source name, or other tier facts."""

    if not kept:
        return []

    problems = []
    seen: set[tuple[str, str]] = set()
    picked: dict[tuple[str, str], Kept] = {}
    first = first_per_source(kept)
    tier_facts = kept[0].record.tier
    for item in kept:
        if item.key in seen:
            problems.append(
                item.problem(
                    "key_repeated",
                    "an earlier line has this source id under this source",
                )
            )

        seen.add(item.key)
        problem = pick_repeated(item, picked)
        if problem is not None:
            problems.append(problem)

        if item.record.source != first[item.source].record.source:
            problems.append(
                item.problem(
                    "source_disagrees",
                    f"the source's facts differ from line {first[item.source].line}'s",
                )
            )

        if item.record.tier != tier_facts:
            problems.append(
                item.problem(
                    "tier_disagrees",
                    f"the tier facts differ from line {kept[0].line}'s",
                )
            )

    return problems


def kept_or_repeated(before: object, now: object) -> bool:
    """Whether a tier fact an input gives agrees with the file's: one of the two says nothing (None, or an empty splits map), or both say the same."""

    return not before or not now or before == now


def tier_file_agrees(declared: TierFile, facts: TierFacts) -> bool:
    """Whether tier.yaml says what the records say, each fact by its Hold.

    The facts held always equal; the facts held once said are each kept or repeated, never
    contradicted: the file takes one with the first input that says it, a later input may say
    nothing of it, and one that says otherwise is refused at the tier_disagrees door. The fact
    held by the tier is folder_problems' own, against the build's flag.
    """

    agreed = all(
        getattr(declared, name) == getattr(facts, name)
        for name in facts_held(Hold.ALWAYS)
    )
    said = [
        (getattr(declared, name), getattr(facts, name))
        for name in facts_held(Hold.ONCE_SAID)
    ]

    return agreed and all(kept_or_repeated(before, now) for before, now in said)


def source_problem(item: Kept, tier: Tier) -> Problem | None:
    """Why the folder's own files for the record's source stop the run: a source folder with no source.yaml, which root check also names, or a source.yaml or LICENSE.md that says otherwise than the record."""

    source = item.source
    held = tier.sources.get(source)
    if held is None and source in tier.folders:
        return item.problem(
            "source_missing",
            "the source's folder under the root has no source.yaml, as a build ended early leaves one; it is removed by hand",
        )

    if held is not None and held != source_document(item.record.source):
        return item.problem(
            "source_disagrees", "source.yaml under the folder says otherwise"
        )

    license_held = tier.licenses.get(source)
    if license_held is not None and license_held != license_bytes(item.record.source):
        return item.problem(
            "source_disagrees", "LICENSE.md under the folder says otherwise"
        )

    return None


def tier_file_problems(
    first: Kept, tier: Tier, truncation: Truncation
) -> list[Problem]:
    """Up to two lines for the first record against tier.yaml, once the tier has one: it counts tokens under another tokenizer than the records' tier facts name, or declares another tool-output truncation than this build's."""

    declared = tier.declared
    if declared is None:
        return []

    problems = []
    if declared.tokenizer != first.record.tier.tokenizer:
        problems.append(
            first.problem(
                "tokenizer_disagrees",
                f"{TIER_FILE} counts tokens under another tokenizer than the records' tier facts name",
            )
        )

    if declared.tool_output_truncation != truncation:
        problems.append(
            first.problem(
                "truncation_disagrees",
                f"{TIER_FILE} declares another tool-output truncation than this build's",
            )
        )

    return problems


def folder_problems(
    kept: list[Kept], tier: Tier, truncation: Truncation
) -> list[Problem]:
    """One line per source whose first record disagrees with the folder's files for it, and up to four for the first record.

    Those: tier.yaml says otherwise than the records' tier facts, counts under another tokenizer
    than they name or declares another truncation than the build's, or the records' tier facts
    declare another tool-output truncation than the build's.
    """

    problems = []
    for item in first_per_source(kept).values():
        problem = source_problem(item, tier)
        if problem is not None:
            problems.append(problem)

    first = kept[0]
    facts = first.record.tier
    if tier.declared is not None and not tier_file_agrees(tier.declared, facts):
        problems.append(
            first.problem(
                "tier_disagrees",
                f"{TIER_FILE} says otherwise than the records' tier facts under the folder",
            )
        )

    problems.extend(tier_file_problems(first, tier, truncation))

    if facts.tool_output_truncation != truncation:
        problems.append(
            first.problem(
                "truncation_disagrees",
                "the records' tier facts declare another tool-output truncation than this build's",
            )
        )

    return problems


def placement_problem(
    item: Kept, holder: str | None, under: str, tier: Tier
) -> Problem | None:
    """Why where the session's id already sits stops its row: under another source of the folder or the input, said as `under` has it, or in a tier beside the root, named with the folder when it is there too.

    Under its own source it holds the same content by construction, since the id is the
    content's hash.
    """

    if holder is not None and holder != item.source:
        return item.problem("session_elsewhere", f"its session is under {under}")

    beside = tier.elsewhere.get(item.session_sha256)
    if beside is not None:
        where = f"in the tier {beside}"
        if holder == item.source:
            where = f"under the folder and {where}"

        return item.problem("session_elsewhere", f"its session is {where}")

    return None


def survey_fact_apart(stored: Known, mine: Known) -> str | None:
    """The first of the survey's three facts the stored row holds otherwise than the record, by the row's field name; None when all three agree."""

    for name in SURVEY_FIELDS:
        if getattr(stored, name) != getattr(mine, name):
            return name

    return None


def disagreement(item: Kept, stored: Known, where: str) -> Problem | None:
    """Why the record cannot stand beside what already names its session: another session under its key, or a field of the row held otherwise.

    The fields: the session model, the run it was picked as, the repository it was picked from, a
    survey fact, or a derived field, the cut figures among them.

    The row's values stay unsaid, and so does the record's session model; a count of the record's
    derived fields is said.
    """

    if stored.session_sha256 != item.session_sha256:
        return item.problem(
            "key_taken", f"{where} holds this source id as another session"
        )

    mine = known_of(item)
    mismatch = mine.derived.mismatch(stored.derived)
    if stored.session_model != mine.session_model:
        mismatch = ("session_model", None)

    if stored.raw_session_sha256 != mine.raw_session_sha256:
        mismatch = ("raw_session_sha256", None)

    if stored.repo_sha256 != mine.repo_sha256:
        mismatch = ("repo_sha256", None)

    unlike_fact = survey_fact_apart(stored, mine)
    if unlike_fact is not None:
        mismatch = (unlike_fact, None)

    if mismatch is None:
        return None

    name, ours = mismatch
    theirs = "the record"
    if ours is not None:
        theirs = f"the record's {ours}"

    return item.problem(
        "index_disagrees",
        f"{where} holds this session with another {name} than {theirs}",
    )


def pick_taken(item: Kept, tier: Tier) -> Problem | None:
    """Why the run the record was picked as cannot name its session in the tier: a stored row of its source names the run as another session.

    None for a record from no pick, a run no stored row of its source names, or one naming the
    record's own session, a rebuild under the same pick. The run's id stays unsaid; the stored
    row is named by its position in its table.
    """

    run = item.row.raw_session_sha256
    if run is None:
        return None

    stored = tier.stored.picked.get((item.source, run))
    if stored is None or stored.session_sha256 == item.session_sha256:
        return None

    number = tier.stored.numbers[Held(item.source, stored.session_sha256)]

    return item.problem(
        "index_disagrees",
        f"row {number} of the source's sessions table holds this raw session hash as another session",
    )


def stored_row(item: Kept, tier: Tier) -> Known | None:
    """The stored row a record must agree with: the one under its key, else the one holding its session under another key, None when the source's table holds neither."""

    stored = tier.stored.known.get(item.key)
    if stored is None:
        stored = tier.stored.by_session.get(item.held)

    return stored


def session_problems(kept: list[Kept], tier: Tier) -> list[Problem]:
    """One line per disagreement that keeps a session from being stored as the record has it.

    Its id placed where the row cannot go, its key reserved for another session, its raw session hash
    held by a stored row as another session, or its fields against the row its key or session
    has or an earlier line for the same session; a session with several has a line each.
    """

    problems = []
    holders: dict[str, Kept] = {}
    first_of: dict[Held, Kept] = {}
    for item in kept:
        holder: str | None = tier.stored.holders.get(item.session_sha256)
        under = UNDER_THE_FOLDER
        earlier_record = holders.setdefault(item.session_sha256, item)
        if holder is None and earlier_record is not item:
            holder = earlier_record.source
            under = f"another source at line {earlier_record.line}"

        problem = placement_problem(item, holder, under, tier)
        if problem is not None:
            problems.append(problem)

        problem = pick_taken(item, tier)
        if problem is not None:
            problems.append(problem)

        stored = stored_row(item, tier)
        earlier = first_of.setdefault(item.held, item)
        if stored is not None:
            problem = disagreement(item, stored, STORED_ROW)
        elif earlier is not item:
            problem = disagreement(item, known_of(earlier), f"line {earlier.line}")
        else:
            continue

        if problem is not None:
            problems.append(problem)

    return problems

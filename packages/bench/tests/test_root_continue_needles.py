"""thirdviewbench root continue under a needle file, over scratch tiers under tmp_path with the stand-in asker: the gate at the row's maker, the re-judge of landed rows, the work folder's settlement and the table's one writer.

The pins cover the held record's cut, the rewrite by the rows changing, one row and one record per
session hash, and the settlement over the whole tier. What would drift silently: a checkpoint text carrying a needle reaching the table or a work
record; a re-judged row staying in the table; a record contradicting the table surviving a rerun;
a second writer of the table landing rows the gate never read. The scratch tiers, the stand-in
asker and the planted needles are helpers/continuation.py's and the other helpers'.
"""

import ast
import errno
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers.continuation import (
    CLAUDE,
    OTHER_SOURCE,
    PLANTED_EMAIL,
    PLANTED_HOST,
    PLANTED_NAME,
    SOURCE,
    StandIn,
    apart_from_counts,
    held_at,
    options_of,
    prompts_at,
    rows_at,
    run,
    session,
    table_row,
    tier_at,
)
from helpers.continue_prompts import prompts_text
from helpers.contracts import place_among
from helpers.endpoint import ENDPOINT_ARGV
from helpers.pack_store import NEEDLES as PLANTED
from helpers.pack_store import needle_file

import thirdviewbench
from thirdviewbench.arguments import NEEDLE_FILE, GivenFolder
from thirdviewbench.contracts.continuations import HeldContinuation, spec_of
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.store import CONTINUATIONS_FILE, SESSIONS_FILE, TIER_FILE
from thirdviewbench.data.build.continuations import continuations as fill
from thirdviewbench.data.build.continuations.compaction import Compactor
from thirdviewbench.data.build.continuations.continuations import (
    ContinueCalls,
    ContinueOptions,
    continue_tier,
)
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    SESSIONS_TABLE,
    read_rows,
    write_rows,
)
from thirdviewbench.readers.needles import STORE_KINDS, needle_id, read_needles
from thirdviewbench.readers.refused import os_words, why

# The needles the gate's pins plant: the house's, and a path, a hand-written example of no machine; the handle is the one of them a model id may spell.
PLANTED_PATH = "/srv/planted-project/notes.md"
PLANTED_HANDLE = PLANTED["handle"]
GATE_NEEDLES = {**PLANTED, "path": PLANTED_PATH}

# The rolling claude compactor's window in words: the claude-code prompt is 22 words and a checkpoint over a nine-word turn 19, so a pass of 29 turn words fits the first request and a ten-word turn after it rolls into the second.
CLAUDE_WINDOW = 55


def held_records(work: Path, tier: GivenFolder) -> list[Path]:
    """The held records under the tier's work folder, each named by its session's hash under its source folder, never the run's report above them."""

    return sorted((work / tier.path.name).glob("*/*.json"))


def carried(kind: str, value: str, place: str = "checkpoints.0.text") -> str:
    """How a row's string carrying a planted needle is said: the renderer's place over the row's contract, then the pack's words with the kind and the id."""

    return f"{place}: carries the needle {kind} {needle_id(kind, value)}"


def test_a_row_string_carrying_a_needle_holds_the_session_and_no_file_gates_nothing(
    tmp_path: Path,
) -> None:
    """A session whose summary carries a needle of the file lands no row, its record naming the row's field by the renderer and the needle by kind and id; under no file the same sessions land.

    The record carries the checkpoints before the hit and no text, and the problem line is the
    record's reason. The planted name in a one-window session, the planted path in the second
    pass of a rolling one (thirty turn words fill the gpt window's first request beside the
    codex prompt, so the path turn rolls into the second), whose first checkpoint rides in the
    record, and a clean session landing beside them. What would drift silently: a place named
    by hand would stop reading the row's contract, and a refused text written to the record
    would carry the value.
    """

    ten = "one two three four five six seven eight nine ten"
    named = session(
        [("user", f"Ask {PLANTED_NAME} about the pager."), ("assistant", "Asked.")],
        "claude-opus-4-5",
    )
    pathed = session(
        [
            ("user", ten),
            ("assistant", f"{ten} {ten}"),
            ("user", f"Read the file at {PLANTED_PATH} before the next step"),
            ("assistant", "Read."),
        ],
        "gpt-5",
        upstream="session-0002",
    )
    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        upstream="session-0003",
    )
    sessions = [named, pathed, clean]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"
    needles = read_needles(needle_file(tmp_path, GATE_NEEDLES), STORE_KINDS)

    filled = continue_tier(
        replace(options_of(tier, path, stand_in, work), needles=needles)
    )
    rows = rows_at(tier)

    assert set(rows) == {clean.session_sha256}
    held_named = held_at(work, tier, named)
    held_pathed = held_at(work, tier, pathed)
    assert held_named is not None
    assert held_pathed is not None
    assert (held_named.reason, held_named.checkpoints, held_named.rejected) == (
        carried("name", PLANTED_NAME),
        [],
        None,
    )
    assert (
        held_pathed.reason,
        [point.up_to_turn for point in held_pathed.checkpoints],
        held_pathed.rejected,
    ) == (carried("path", PLANTED_PATH, "checkpoints.1.text"), [2], None)
    assert held_pathed.checkpoints[0].text.endswith(f"Summary: {ten}\n")
    assert held_at(work, tier, clean) is None
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, named)}: {carried('name', PLANTED_NAME)}",
        (
            f"{SOURCE}/{table_row(sessions, pathed)}: "
            f"{carried('path', PLANTED_PATH, 'checkpoints.1.text')}"
        ),
    ]
    assert (
        filled.outcomes[0].landed,
        filled.outcomes[0].held,
        filled.outcomes[0].rejudged,
        filled.outcomes[0].calls,
    ) == (1, 2, 0, 8)
    records = "".join(
        record.read_text(encoding="utf-8")
        for record in sorted(held_records(work, tier))
    )
    printed = "\n".join(filled.outcomes[0].problems)
    assert records.count("session_sha256") == 2
    for value in (PLANTED_NAME, PLANTED_PATH):
        assert value not in records
        assert value not in printed

    ungated = tier_at(tmp_path / "ungated", sessions)
    again = StandIn(prompts)
    filled = continue_tier(options_of(ungated, path, again, tmp_path / "work-ungated"))
    rows = rows_at(ungated)

    assert set(rows) == {row.session_sha256 for row in sessions}
    assert PLANTED_NAME in rows[named.session_sha256].checkpoints[0].text
    assert PLANTED_PATH in rows[pathed.session_sha256].checkpoints[1].text
    assert (filled.outcomes[0].held, filled.outcomes[0].problems) == (0, [])


def test_a_held_records_texts_are_cut_at_the_writer_and_an_identity_hit_refuses_the_run(
    tmp_path: Path,
) -> None:
    """Whatever held the session, the record written keeps no text carrying a needle, and a needle in the record's own identity, the operator's model id, refuses the run before anything is written.

    A stage fault's record loses the checkpoints from the first carrying a needle and its
    refused text. A session rolling under a claude compactor windowed at CLAUDE_WINDOW words,
    whose first pass quotes the planted path and whose second faults the heading check twice
    with the planted email in its summary: the record carries the fault's reason, no checkpoint
    and no text. A compactor whose id is the planted handle: the row's
    hold names compactor_model, the record cannot be made clean, the fill ends at the row by
    the source's position in the listing and no file under the work folder. What would drift
    silently: a check at the row's maker alone would write the compactor's own refused text and
    the earlier checkpoints unread.
    """

    ten = "one two three four five six seven eight nine ten"
    faulting = session(
        [
            ("user", f"Read the file at {PLANTED_PATH} before the next step"),
            ("assistant", f"{ten} {ten}"),
            (
                "user",
                f"Mail {PLANTED_EMAIL} today, and keep the plan short [no heading]",
            ),
            ("assistant", "Done."),
        ],
        "claude-opus-4-5",
    )
    sessions = [faulting]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"
    needles = read_needles(needle_file(tmp_path, GATE_NEEDLES), STORE_KINDS)
    windowed = Compactor(CLAUDE.endpoint, CLAUDE.id, CLAUDE_WINDOW)
    listed = len(prompts.styles["claude-code"].headings)
    reason = (
        f"stage 1, checkpoint 2: the output lacks heading 1 of {listed} in order, twice"
    )

    filled = continue_tier(
        replace(
            options_of(tier, path, stand_in, work, compactors=[windowed]),
            needles=needles,
        )
    )

    assert rows_at(tier) == {}
    held = held_at(work, tier, faulting)
    assert held is not None
    assert (held.reason, held.checkpoints, held.rejected) == (reason, [], None)
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, faulting)}: {reason}"
    ]
    record = (
        work / tier.path.name / SOURCE / f"{faulting.session_sha256}.json"
    ).read_text(encoding="utf-8")
    for value in (PLANTED_PATH, PLANTED_EMAIL):
        assert value not in record

    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    other = tier_at(tmp_path / "other", [clean])
    other_work = tmp_path / "other-work"
    planted = Compactor("example", PLANTED_HANDLE)
    options = replace(
        options_of(other, path, StandIn(prompts), other_work, compactors=[planted]),
        needles=needles,
    )

    with pytest.raises(ValueError, match="compactor_model") as refused:
        continue_tier(options)

    assert str(refused.value) == (
        "source 1 row 1: the held record carries the needle handle "
        f"{needle_id('handle', PLANTED_HANDLE)} at compactor_model"
    )
    assert PLANTED_HANDLE not in str(refused.value)
    assert not other_work.exists()
    assert rows_at(other) == {}


def test_a_prompts_file_whose_product_carries_a_needle_is_refused_before_any_table_or_record_is_written(
    tmp_path: Path,
) -> None:
    """A prompts file whose product carries a planted needle: refused by the file's role, the field and the needle's kind, the value in no line, before any source is opened, so its table, tier.yaml and the work folder stay as they were.

    What would drift silently: the check run per source once its table was replaced, so a
    refused run would leave a regenerated table under the old pin and no record of the spec
    it came from.
    """

    row = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    tier = tier_at(tmp_path / "public", [row])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    assert continue_tier(options_of(tier, path, StandIn(prompts), work)).pinned
    table = tier.path / "sources" / SOURCE / CONTINUATIONS_FILE
    declared = tier.path / TIER_FILE
    before = (table.read_bytes(), declared.read_bytes(), sorted(work.rglob("*")))
    named = prompts_text().replace(
        'product: "Example claude-code"', f'product: "{PLANTED_NAME} Harness"'
    )
    assert named != prompts_text()
    planted, planted_path = prompts_at(tmp_path / "prompts-2.yaml", named)
    assert spec_of(planted) != spec_of(prompts)
    needles = read_needles(needle_file(tmp_path, GATE_NEEDLES), STORE_KINDS)
    stand_in = StandIn(planted)

    with pytest.raises(ValueError) as refused:
        continue_tier(
            replace(options_of(tier, planted_path, stand_in, work), needles=needles)
        )

    assert str(refused.value) == (
        "the prompts file's spec carries the needle name "
        f"{needle_id('name', PLANTED_NAME)} at prompts "
        f"{place_among(planted.styles, 'claude-code')}, product"
    )
    assert PLANTED_NAME not in str(refused.value)
    assert (
        table.read_bytes(),
        declared.read_bytes(),
        sorted(work.rglob("*")),
    ) == before
    assert stand_in.requests == []


def test_a_source_named_by_a_needle_is_refused_by_its_position_never_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A source whose folder and stored source are the planted handle: the row's hold at `source` makes a record whose identity carries the needle, and the refusal places the row by the source's position and number, never by the name it reports.

    Two sources, the named one placed by the names' POSIX sort: the command ends on one stderr
    line, `source N row 1` with N the named source's position in that sort, and the field, with
    no source line and no problem line, the clean source's row landed and no work folder made. What would drift silently: a place by
    the listed name, which prints the needle the refusal reports at source.
    """

    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    named = session(
        [("user", "Fix the footer."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        source=PLANTED_HANDLE,
    )
    tier = tier_at(tmp_path / "public", [clean, named])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    stand_in = StandIn(prompts)

    def with_stand_in(options: ContinueOptions) -> fill.TierFill:
        return continue_tier(
            replace(options, calls=ContinueCalls(asker=stand_in.asker))
        )

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", with_stand_in)
    monkeypatch.setenv(NEEDLE_FILE, str(needle_file(tmp_path, GATE_NEEDLES)))
    line = [
        str(tier.path),
        "--compactors",
        "example:claude-compactor",
        "--prompts",
        str(path),
        "--work",
        str(work),
        *ENDPOINT_ARGV,
    ]

    code, out, err = run(line, capsys)

    assert (code, out) == (1, [])
    # The named source's position is its place in the listing, the names' POSIX sort.
    position = sorted((SOURCE, PLANTED_HANDLE)).index(PLANTED_HANDLE) + 1
    assert err == [
        (
            f"root continue: source {position} row 1: the held record carries the needle handle "
            f"{needle_id('handle', PLANTED_HANDLE)} at source"
        )
    ]
    assert PLANTED_HANDLE not in "\n".join(err)
    assert set(rows_at(tier)) == {clean.session_sha256}
    assert rows_at(tier, PLANTED_HANDLE) == {}
    assert not work.exists()


def test_a_rerun_rejudges_every_landed_row_and_a_row_carrying_a_needle_leaves_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Over a table filled under no file, a run under the file NEEDLE_FILE names re-judges every landed row before its new work: a row carrying a needle leaves the table and its session is continued again.

    The session lands a clean row or is held again, every other row stays equal by content, and
    the command's line counts the rows re-judged. A row edited by hand to carry the planted
    email in its checkpoint text, its session's turns clean, lands again clean and its record
    goes; a row whose session's turns carry the planted name is held again under the same
    reason, its record staying. What would drift silently: a rerun that read the landed rows as
    current would carry a hit through every later run.
    """

    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    edited = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        upstream="session-0002",
    )
    named = session(
        [("user", f"Ask {PLANTED_NAME} about the cache."), ("assistant", "Asked.")],
        "claude-opus-4-5",
        upstream="session-0003",
    )
    faulting = session(
        [
            ("user", f"Mail {PLANTED_EMAIL} today [no heading]"),
            ("assistant", "Mailed."),
        ],
        "claude-opus-4-5",
        upstream="session-0004",
    )
    sessions = [clean, edited, named, faulting]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    stand_ins = [StandIn(prompts), StandIn(prompts)]
    listed = len(prompts.styles["claude-code"].headings)
    fault = (
        f"stage 1, checkpoint 1: the output lacks heading 1 of {listed} in order, twice"
    )

    def with_stand_in(options: ContinueOptions) -> fill.TierFill:
        return continue_tier(
            replace(options, calls=ContinueCalls(asker=stand_ins.pop(0).asker))
        )

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", with_stand_in)
    line = [
        str(tier.path),
        "--compactors",
        "example:claude-compactor",
        "--prompts",
        str(path),
        "--work",
        str(work),
        *ENDPOINT_ARGV,
    ]

    code, out, err = run(line, capsys)
    before = rows_at(tier)

    assert code == 1
    assert apart_from_counts(out) == [
        f"{SOURCE}: 4 session(s), 0 kept, 3 landed, 1 held, 8 call(s)",
        "tier.yaml: continuations pinned",
    ]
    assert err == [
        f"{SOURCE}/{table_row(sessions, faulting)}: {fault}",
        f"1 problem(s) under {tier.path}",
    ]
    assert set(before) == {
        clean.session_sha256,
        edited.session_sha256,
        named.session_sha256,
    }

    table = tier.path / "sources" / SOURCE / CONTINUATIONS_FILE
    rows = read_rows(table, CONTINUATIONS_TABLE)
    (point,) = rows[1].checkpoints
    rows[1] = rows[1].model_copy(
        update={
            "checkpoints": [
                point.model_copy(
                    update={
                        "text": f"{point.text}Contact {PLANTED_EMAIL} for the rest.\n"
                    }
                )
            ]
        }
    )
    write_rows(
        table, CONTINUATIONS_TABLE, rows, metadata=fill.spec_metadata(spec_of(prompts))
    )
    monkeypatch.setenv(NEEDLE_FILE, str(needle_file(tmp_path, GATE_NEEDLES)))

    code, out, err = run(line, capsys)
    after = rows_at(tier)

    assert code == 1
    assert apart_from_counts(out) == [
        (
            f"{SOURCE}: 4 session(s), 1 kept, 1 landed, 2 held, 6 call(s), "
            "2 landed row(s) re-judged and held"
        ),
        "tier.yaml: continuations unchanged",
    ]
    assert err == [
        f"{SOURCE}/{CONTINUATIONS_FILE} row 2: {carried('email', PLANTED_EMAIL)}",
        f"{SOURCE}/{CONTINUATIONS_FILE} row 3: {carried('name', PLANTED_NAME)}",
        f"{SOURCE}/{table_row(sessions, named)}: {carried('name', PLANTED_NAME)}",
        f"{SOURCE}/{table_row(sessions, faulting)}: {fault}",
        f"4 problem(s) under {tier.path}",
    ]
    assert set(after) == {clean.session_sha256, edited.session_sha256}
    assert after[clean.session_sha256] == before[clean.session_sha256]
    assert after[edited.session_sha256] == before[edited.session_sha256]
    assert held_at(work, tier, edited) is None
    held = held_at(work, tier, named)
    assert held is not None
    assert (held.reason, held.checkpoints, held.rejected) == (
        carried("name", PLANTED_NAME),
        [],
        None,
    )
    refaulted = held_at(work, tier, faulting)
    assert refaulted is not None
    assert (refaulted.reason, refaulted.checkpoints, refaulted.rejected) == (
        fault,
        [],
        None,
    )
    records = "".join(
        record.read_text(encoding="utf-8")
        for record in sorted(held_records(work, tier))
    )
    assert records.count("session_sha256") == 2
    for value in (PLANTED_NAME, PLANTED_EMAIL):
        assert value not in records
    assert stand_ins == []


def test_the_rewrite_follows_the_rows_changing_and_a_repeated_hash_is_written_once(
    tmp_path: Path,
) -> None:
    """A re-judged row leaves the table even when the sessions table repeats a clean session's hash under another source id, so the rows to write count as many as the rows read; a hash the sessions table repeats is written once.

    The rewrite follows the rows differing from the rows read, never their count. Read back
    through pyarrow, apart from the fill's own reader. What would drift silently: a rewrite
    gated by a count kept a row carrying a needle in the table while the line counted it as
    re-judged and held.
    """

    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    named = session(
        [("user", f"Ask {PLANTED_NAME} about the cache."), ("assistant", "Asked.")],
        "claude-opus-4-5",
        upstream="session-0002",
    )
    copy = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        upstream="session-0003",
    )
    tier = tier_at(tmp_path / "public", [clean, named])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    table = tier.path / "sources" / SOURCE / CONTINUATIONS_FILE

    continue_tier(options_of(tier, path, StandIn(prompts), work))

    assert copy.session_sha256 == clean.session_sha256
    assert pq.read_table(table).column("session_sha256").to_pylist() == [
        clean.session_sha256,
        named.session_sha256,
    ]

    sessions = [clean, named, copy]
    write_rows(tier.path / "sources" / SOURCE / SESSIONS_FILE, SESSIONS_TABLE, sessions)
    needles = read_needles(needle_file(tmp_path, GATE_NEEDLES), STORE_KINDS)
    filled = continue_tier(
        replace(options_of(tier, path, StandIn(prompts), work), needles=needles)
    )
    read_back = pq.read_table(table).to_pylist()

    assert [row["session_sha256"] for row in read_back] == [clean.session_sha256]
    assert PLANTED_NAME not in "".join(
        point["text"] for row in read_back for point in row["checkpoints"]
    )
    assert (
        filled.outcomes[0].sessions,
        filled.outcomes[0].kept,
        filled.outcomes[0].landed,
        filled.outcomes[0].held,
        filled.outcomes[0].rejudged,
    ) == (3, 1, 0, 1, 1)
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{CONTINUATIONS_FILE} row 2: {carried('name', PLANTED_NAME)}",
        f"{SOURCE}/{table_row(sessions, named)}: {carried('name', PLANTED_NAME)}",
    ]
    held = held_at(work, tier, named)
    assert held is not None
    assert (held.checkpoints, held.rejected) == ([], None)


@pytest.mark.parametrize("marker", ["[host later]", "[host first]"])
def test_two_sessions_of_one_hash_settle_to_one_row_and_no_record_in_either_order(
    tmp_path: Path, marker: str
) -> None:
    """Two sessions of one hash under two source ids, one answer landing and the other carrying a needle, in either order: the table keeps the landed row once and the work folder no record for the hash.

    So a rerun keeps the row with no call and nothing held; each attempt keeps its own problem
    line. What would drift silently: a record written per attempt beside a table kept per hash left a
    landed hash's record behind whenever the held attempt came second, and no later run removed
    it.
    """

    first = session(
        [("user", f"Fix the pager. {marker}"), ("assistant", "Fixed.")],
        "claude-opus-4-5",
    )
    second = session(
        [("user", f"Fix the pager. {marker}"), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        upstream="session-0002",
    )
    sessions = [first, second]
    held_session = second if marker == "[host later]" else first
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    table = tier.path / "sources" / SOURCE / CONTINUATIONS_FILE
    needles = read_needles(
        needle_file(tmp_path, {**GATE_NEEDLES, "host": PLANTED_HOST}), STORE_KINDS
    )

    filled = continue_tier(
        replace(
            options_of(tier, path, StandIn(prompts), work), needles=needles, parallel=1
        )
    )
    read_back = pq.read_table(table).to_pylist()

    assert first.session_sha256 == second.session_sha256
    assert [row["session_sha256"] for row in read_back] == [first.session_sha256]
    assert PLANTED_HOST not in "".join(
        point["text"] for row in read_back for point in row["checkpoints"]
    )
    assert sorted(held_records(work, tier)) == []
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, held_session)}: {carried('host', PLANTED_HOST)}"
    ]
    assert (
        filled.outcomes[0].kept,
        filled.outcomes[0].landed,
        filled.outcomes[0].held,
    ) == (0, 1, 1)

    again = continue_tier(
        replace(
            options_of(tier, path, StandIn(prompts), work), needles=needles, parallel=1
        )
    )

    assert (
        again.outcomes[0].kept,
        again.outcomes[0].landed,
        again.outcomes[0].held,
        again.outcomes[0].calls,
        again.outcomes[0].problems,
    ) == (1, 0, 0, 0, [])
    assert sorted(held_records(work, tier)) == []


def test_a_rerun_removes_every_record_of_a_hash_the_table_holds_or_no_session_holds(
    tmp_path: Path,
) -> None:
    """After a run the work folder holds the records of the held hashes absent from the table and nothing else: a rerun that attempts nothing removes a stale record of a kept hash and a record of a hash no session holds.

    The stale record is one an earlier writer left under a kept session. The state is built by hand as an earlier run left it: two sessions of one hash landed once,
    then a held record for that hash, its refused text carrying the planted email, and a record
    for a hash the sessions table does not hold. What would drift silently: a settlement over the
    attempts alone never saw a kept hash, so its stale record, the needle text included,
    survived every rerun.
    """

    first = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    second = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        upstream="session-0002",
    )
    tier = tier_at(tmp_path / "public", [first, second])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    table = tier.path / "sources" / SOURCE / CONTINUATIONS_FILE

    continue_tier(options_of(tier, path, StandIn(prompts), work))
    before = pq.read_table(table).to_pylist()

    assert [row["session_sha256"] for row in before] == [first.session_sha256]
    folder = work / tier.path.name / SOURCE
    folder.mkdir(parents=True)
    orphan = "f" * 64
    for digest, rejected in (
        (first.session_sha256, f"Summary: mail {PLANTED_EMAIL} today.\n"),
        (orphan, None),
    ):
        stale = HeldContinuation(
            source=SOURCE,
            session_sha256=digest,
            style="claude-code",
            compactor_model=CLAUDE.id,
            reviewer_model=CLAUDE.id,
            reason="stage 1, checkpoint 1: the output lacks heading 1 of 3 in order, twice",
            checkpoints=[],
            rejected=rejected,
        )
        (folder / f"{digest}.json").write_text(
            stale.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    needles = read_needles(needle_file(tmp_path, GATE_NEEDLES), STORE_KINDS)

    again = continue_tier(
        replace(options_of(tier, path, StandIn(prompts), work), needles=needles)
    )

    assert pq.read_table(table).to_pylist() == before
    assert sorted(folder.glob("*.json")) == []
    assert (
        again.outcomes[0].sessions,
        again.outcomes[0].kept,
        again.outcomes[0].landed,
        again.outcomes[0].held,
        again.outcomes[0].rejudged,
        again.outcomes[0].calls,
        again.outcomes[0].problems,
    ) == (2, 1, 0, 0, 0, 0, [])


STORE_MODULE = "thirdviewbench.data.store"


@dataclass(frozen=True)
class StoreBindings:
    """What one module binds the store's names to: the names bound to write_rows, the spellings bound to the store module, and the names bound to one table."""

    callees: frozenset[str]
    modules: frozenset[str]
    tables: frozenset[str]

    def is_writer(self, func: ast.expr) -> bool:
        """Whether the call's callee is the store's write_rows, by the imported name or the module's attribute."""

        if isinstance(func, ast.Name):
            return func.id in self.callees

        return (
            isinstance(func, ast.Attribute)
            and func.attr == "write_rows"
            and ast.unparse(func.value) in self.modules
        )

    def is_table(self, expr: ast.expr | None, table: str) -> bool:
        """Whether the expression is the table, by the imported name or the module's attribute."""

        if isinstance(expr, ast.Name):
            return expr.id in self.tables

        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == table
            and ast.unparse(expr.value) in self.modules
        )


def imported_from(node: ast.ImportFrom, package: str) -> str:
    """The absolute module a from-import names, a relative one resolved against `package`, the importing module's own package."""

    if node.level == 0:
        return node.module or ""

    parts = package.split(".")
    base = parts[: len(parts) - node.level + 1]

    return ".".join([*base, node.module] if node.module else base)


def imports_in(scope: ast.AST) -> list[ast.Import | ast.ImportFrom]:
    """The scope's own import statements, outside any function it holds."""

    found: list[ast.Import | ast.ImportFrom] = []
    pending: list[ast.AST] = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        pending.extend(ast.iter_child_nodes(node))

    return found


def bindings_of(
    scope: ast.AST, table: str, package: str, bound: StoreBindings
) -> StoreBindings:
    """The bindings with the scope's own imports added: the store's write_rows, the store module itself and `table`, absolute or relative, aliases included."""

    callees = set(bound.callees)
    modules = set(bound.modules)
    tables = set(bound.tables)
    for node in imports_in(scope):
        if isinstance(node, ast.ImportFrom):
            source = imported_from(node, package)
            if source == STORE_MODULE:
                callees.update(
                    a.asname or a.name for a in node.names if a.name == "write_rows"
                )
                tables.update(a.asname or a.name for a in node.names if a.name == table)
            elif source == STORE_MODULE.rpartition(".")[0]:
                modules.update(
                    a.asname or a.name for a in node.names if a.name == "store"
                )
        elif isinstance(node, ast.Import):
            modules.update(
                a.asname or a.name for a in node.names if a.name == STORE_MODULE
            )

    return StoreBindings(frozenset(callees), frozenset(modules), frozenset(tables))


def table_argument(call: ast.Call) -> ast.expr | None:
    """The call's table argument, the second positional or `table=`, None when neither is given."""

    if len(call.args) > 1:
        return call.args[1]

    return next((k.value for k in call.keywords if k.arg == "table"), None)


def assignments_in(scope: ast.AST, *, whole: bool) -> list[tuple[ast.Name, ast.expr]]:
    """The scope's assignments of one name, target and value: every one under `scope` when `whole`, else those outside any function it holds, the module's own."""

    found: list[tuple[ast.Name, ast.expr]] = []
    pending: list[ast.AST] = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        if not whole and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            found.extend((t, node.value) for t in targets if isinstance(t, ast.Name))
        pending.extend(ast.iter_child_nodes(node))

    return found


def bound_by(
    assignments: list[tuple[ast.Name, ast.expr]], bound: StoreBindings, table: str
) -> StoreBindings:
    """The bindings with the assigned names added, for the callee, the store module and the table alike: a name assigned write_rows, the module or the table, or a name already bound to one of them, until no assignment adds one."""

    callees = set(bound.callees)
    modules = set(bound.modules)
    tables = set(bound.tables)
    while True:
        named = StoreBindings(frozenset(callees), frozenset(modules), frozenset(tables))
        new_callees = {
            t.id
            for t, value in assignments
            if t.id not in callees and named.is_writer(value)
        }
        new_modules = {
            t.id
            for t, value in assignments
            if t.id not in modules
            and isinstance(value, (ast.Name, ast.Attribute))
            and ast.unparse(value) in modules
        }
        new_tables = {
            t.id
            for t, value in assignments
            if t.id not in tables and named.is_table(value, table)
        }
        if not new_callees and not new_modules and not new_tables:
            return named

        callees |= new_callees
        modules |= new_modules
        tables |= new_tables


@dataclass(frozen=True)
class Scope:
    """One place a call may sit: its name (`<module>` for the module body), the functions enclosing it from the outside in, itself last, and the calls that are its own and no nested function's."""

    name: str
    chain: tuple[ast.AST, ...]
    calls: frozenset[int]


def scopes_of(tree: ast.Module) -> list[Scope]:
    """The module's scopes: the module body, and every function with the functions enclosing it, each owning the calls inside no function nested in it."""

    def calls_in(node: ast.AST) -> set[int]:
        return {id(call) for call in ast.walk(node) if isinstance(call, ast.Call)}

    scopes: list[Scope] = []

    def visit(node: ast.AST, chain: tuple[ast.AST, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested = [
                    inner
                    for inner in ast.walk(child)
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and inner is not child
                ]
                own = calls_in(child) - set().union(*(calls_in(g) for g in nested))
                scopes.append(Scope(child.name, (*chain, child), frozenset(own)))
                visit(child, (*chain, child))
            else:
                visit(child, chain)

    visit(tree, ())
    nested_all = (
        set().union(*(calls_in(s.chain[-1]) for s in scopes)) if scopes else set()
    )
    scopes.append(Scope("<module>", (), frozenset(calls_in(tree) - nested_all)))

    return scopes


def table_writers(package: Path, table: str) -> set[tuple[str, str]]:
    """Every scope of the package calling the store's write_rows over `table`, by module and function name, `<module>` for a call outside every function.

    What the walk binds: the module's top-level imports, absolute or relative (an initializer's
    counted from its own folder), with their aliases, and a function's own imports inside that
    function alone; the store module itself under any spelling, an assigned alias of it
    included; the module's own top-level assignments, then each enclosing function's own and the
    scope's own, never a sibling function's; a renamed callee and a renamed table alike; the
    table read positional or keyed. Beyond it: a callee or table reached through another
    module's re-export, or a name computed at run time.
    """

    writers: set[tuple[str, str]] = set()
    for module in sorted(package.rglob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        relative = module.relative_to(package).with_suffix("")
        # The module's own package, what a relative import counts from: the folders above it, an initializer's the folder it opens.
        owner = ".".join([package.name, *relative.parts][:-1])
        none = StoreBindings(frozenset(), frozenset(), frozenset())
        at_module = bound_by(
            assignments_in(tree, whole=False),
            bindings_of(tree, table, owner, none),
            table,
        )
        for scope in scopes_of(tree):
            bound = at_module
            for function in scope.chain:
                bound = bindings_of(function, table, owner, bound)
                bound = bound_by(assignments_in(function, whole=False), bound, table)
            for call in ast.walk(scope.chain[-1] if scope.chain else tree):
                if (
                    isinstance(call, ast.Call)
                    and id(call) in scope.calls
                    and bound.is_writer(call.func)
                    and bound.is_table(table_argument(call), table)
                ):
                    writers.add((module.relative_to(package).as_posix(), scope.name))

    return writers


def test_the_continuations_table_has_one_writer_whose_rows_pass_the_needle_gate() -> (
    None
):
    """Every write of the continuations table in the package is the fill's, in filled() of the continuation module, so every row the table takes was made under the needle gate.

    A second writer, under any spelling or binding of the callee or the table the module's own
    text resolves (table_writers says which), in a function or at a module's top level, would
    land rows the gate never read.
    """

    package = Path(thirdviewbench.__file__).resolve().parent

    assert table_writers(package, "CONTINUATIONS_TABLE") == {
        ("data/build/continuations/continuations.py", "filled")
    }


@pytest.mark.parametrize("leaving", [SOURCE, OTHER_SOURCE])
def test_a_source_that_leaves_the_tier_loses_its_records_in_either_listing_order(
    tmp_path: Path, leaving: str
) -> None:
    """The work folder is settled whole after the run, so a source the tier no longer lists loses its records, the refused text in them included, whichever side of the listing it sat on; the staying source's row is kept with no call.

    What would drift silently: a settlement run per processed source never saw a source that
    left the tier, and its records, a needle's text among them, survived every rerun.
    """

    staying = OTHER_SOURCE if leaving == SOURCE else SOURCE
    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        source=staying,
    )
    faulting = session(
        [
            ("user", f"Mail {PLANTED_EMAIL} today [no heading]"),
            ("assistant", "Mailed."),
        ],
        "claude-opus-4-5",
        source=leaving,
        upstream="session-0002",
    )
    tier = tier_at(tmp_path / "public", [clean, faulting])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    table = tier.path / "sources" / staying / CONTINUATIONS_FILE

    continue_tier(options_of(tier, path, StandIn(prompts), work))
    before = pq.read_table(table).to_pylist()

    assert held_at(work, tier, faulting) is not None
    shutil.rmtree(tier.path / "sources" / leaving)
    needles = read_needles(needle_file(tmp_path, GATE_NEEDLES), STORE_KINDS)

    again = continue_tier(
        replace(options_of(tier, path, StandIn(prompts), work), needles=needles)
    )

    assert pq.read_table(table).to_pylist() == before
    assert sorted(held_records(work, tier)) == []
    assert [str(outcome.source) for outcome in again.outcomes] == [staying]
    assert (
        again.outcomes[0].kept,
        again.outcomes[0].calls,
        again.outcomes[0].problems,
    ) == (1, 0, [])


def test_a_refused_cleanup_is_said_by_the_work_folder_as_given_never_the_tiers_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record the settlement cannot remove is said by a fixed role and the work folder as given, never by the tier folder's resolved name, which a root given as `.` never spelled.

    What would drift silently: the resolved basename of the root in the placed line, the
    resolved-argument leak the house's lines never carry.
    """

    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    tier = tier_at(tmp_path / "public", [clean])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    stale = work / tier.path.name / SOURCE / f"{'e' * 64}.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}\n", encoding="utf-8")
    denied = PermissionError(errno.EACCES, "Permission denied", str(stale))
    real_unlink = Path.unlink

    def refusing(self: Path, missing_ok: bool = False) -> None:
        if self == stale:
            raise denied

        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refusing)
    monkeypatch.chdir(tier.path)
    relative = GivenFolder(Given("."), tier.path)

    with pytest.raises(OSError) as refused:
        continue_tier(
            replace(options_of(tier, path, StandIn(prompts), work), root=relative)
        )

    assert (
        os_words(refused.value) == f"the tier's work folder under {work}: {why(denied)}"
    )
    assert tier.path.name not in os_words(refused.value)


def test_a_source_whose_table_refuses_keeps_its_records(tmp_path: Path) -> None:
    """A source the run did not read, its sessions table refused by the reader, keeps the records an earlier run left: the one named exception to the settlement, since the run knows nothing of its held hashes; the other source is settled as usual."""

    clean = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    faulting = session(
        [("user", "Fix the reader. [no heading]"), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        source=OTHER_SOURCE,
        upstream="session-0002",
    )
    tier = tier_at(tmp_path / "public", [clean, faulting])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"

    continue_tier(options_of(tier, path, StandIn(prompts), work))
    held = held_at(work, tier, faulting)

    assert held is not None
    damaged = tier.path / "sources" / OTHER_SOURCE / SESSIONS_FILE
    damaged.write_bytes(b"not parquet")

    again = continue_tier(options_of(tier, path, StandIn(prompts), work))

    assert held_at(work, tier, faulting) == held
    assert {
        str(outcome.source): (outcome.kept, outcome.calls, outcome.problems)
        for outcome in again.outcomes
    } == {
        OTHER_SOURCE: (
            0,
            0,
            [f"{OTHER_SOURCE}/{SESSIONS_FILE}: not a Parquet file the reader takes"],
        ),
        SOURCE: (1, 0, []),
    }

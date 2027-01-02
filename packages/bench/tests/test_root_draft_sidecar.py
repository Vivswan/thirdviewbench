"""The dropped-sessions sidecar under every door: the one record of a session that ended without a kept line, its reason set closed at the type, and the report counting what the sidecar lists."""

import json
import typing
from pathlib import Path

import pytest
from helpers.root_draft import (
    DATA,
    LOG_A,
    LOG_B,
    SESSION_B,
    UPSTREAM_A,
    UPSTREAM_B,
    UPSTREAM_C,
    dropped_of,
    identified,
    log_of,
    options,
    query_request,
    scripted,
)
from helpers.store_tier import planted_tier
from pydantic import ValidationError

from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.store import SESSIONS_FILE
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.draft.options import REPORT_SUFFIX
from thirdviewbench.data.build.draft.records import (
    Drop,
    Dropped,
    DropReason,
    Needle,
    Oversize,
    ProviderRefused,
    UnderStandard,
)
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import dropped_path
from thirdviewbench.data.store import SESSIONS_TABLE, read_rows
from thirdviewbench.readers.refused import FileRefusalError

# The source the helpers' logs options name, which every logs-door record and sidecar line carries.
SOURCE = "reader"

# The hand-written records root build's own writer stages a tier from, and the agentic source among them, first in the tier's listing.
RECORDS = DATA.parent / "root-build" / "records.jsonl"
AGENT = "example-agent"
STAGING = Reading("staging")

# Scripted replies too weak to keep: every drafter's queries under the floor in the first round and the redraft.
WEAK = {"json": {"queries": ["weak one", "weak two"], "full_detail": "weak all"}}


def weak_session(session: str) -> dict[str, object]:
    """Scripted replies that drop the session as under the standard."""

    return {
        query_request(session, drafter, round_number): WEAK
        for round_number in (0, 1)
        for drafter in "abc"
    }


def test_a_session_dropped_under_the_logs_door_is_one_sidecar_line_with_its_identity_and_reason_and_the_report_counts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under the logs door, which had no sidecar before, a too-thin session must be one sidecar line, its source and session id with the reason's own fields.

    The report counts it per source and reason and lists nothing: the dropped session's ids
    stand in the report's selected list alone, the run's selection in walk order, and nowhere
    else; the stderr line names the reason's words.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, weak_session(SESSION_B))

    report = draft(options(out, paths=(LOG_B,)))

    assert dropped_of(out) == [
        Dropped(
            source=identified(SOURCE),
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            drop=UnderStandard(short="queries"),
        )
    ]
    assert (report.dropped, report.drops(), report.kept) == (
        {SOURCE: {"under-standard": 1}},
        1,
        [],
    )
    assert f"session {SESSION_B}: dropped, under --queries" in capsys.readouterr().err
    document = json.loads(report.model_dump_json())
    assert document["selected"] == [UPSTREAM_B]
    del document["selected"]
    assert UPSTREAM_B not in json.dumps(document) and SESSION_B not in json.dumps(
        document
    )


def test_a_sidecar_aliased_to_the_records_file_is_refused_under_the_logs_door_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link at the sidecar's name to the records file must be refused before any call under the logs door too, now that every door writes the sidecar: the aliased file would be overwritten by the records' promotion."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    dropped_path(out).symlink_to(out)

    with pytest.raises(FileRefusalError) as refusal:
        draft(options(out))

    assert str(refusal.value) == (
        "the drops beside records.jsonl: one file with the records file, its report or "
        "its candidates file"
    )
    assert not (counts / "drafts.jsonl").exists()
    assert not out.with_suffix(REPORT_SUFFIX).exists()


@pytest.mark.parametrize(
    "drop",
    [
        UnderStandard(short="facts"),
        Oversize(caught="budget", status=None),
        Oversize(caught="provider", status=413),
        ProviderRefused(status=403),
        Needle(
            kind="email",
            id=("0123456789ab" * 6)[:64],
            place="trajectory.queries.0.prompt",
        ),
    ],
    ids=[
        "under-standard",
        "oversize at the budget",
        "oversize at the provider",
        "provider-refused",
        "needle",
    ],
)
def test_every_reason_round_trips_through_the_sidecar_line_under_its_name(
    drop: UnderStandard | Oversize | ProviderRefused | Needle,
) -> None:
    """Each reason's record must come back as itself from a sidecar line, told apart by the reason's name alone, so a reader of the sidecar needs no second field to know the shape."""

    line = Dropped(
        source=identified(SOURCE),
        source_id=identified(UPSTREAM_B),
        session_sha256=SESSION_B,
        drop=drop,
    )

    read = Dropped.model_validate_json(line.model_dump_json())

    assert (read.drop, type(read.drop)) == (drop, type(drop))


@pytest.mark.parametrize(
    ("caught", "status"),
    [("budget", 413), ("provider", None), ("provider", 500)],
    ids=[
        "a status at the budget",
        "no status at the provider",
        "a status that is not 400 or 413",
    ],
)
def test_an_oversize_drop_carries_a_status_with_the_providers_catch_alone(
    caught: str, status: int | None
) -> None:
    """A status at the budget, which makes no call, none at the provider, whose refusal is its status, or a status other than the two that say the request was too long, must be refused at construction."""

    with pytest.raises(ValidationError):
        Oversize.model_validate({"caught": caught, "status": status})


def asked_lines(counts: Path) -> int:
    """The draft requests the stand-in has recorded so far."""

    ledger = counts / "drafts.jsonl"
    if not ledger.exists():
        return 0

    return len(ledger.read_text(encoding="utf-8").splitlines())


def test_a_rerun_asks_no_dropped_session_again_and_counts_it_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session one run dropped must not be drafted by the next: the sidecar is the resume's cursor beside the records file, so the rerun sends no request, counts the session done and selects nothing."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, weak_session(SESSION_B))

    first = draft(options(out, paths=(LOG_B,)))
    asked_before = asked_lines(counts)
    again = draft(options(out, paths=(LOG_B,)))

    assert (first.drops(), first.done) == (1, 0)
    assert (again.sessions, again.done, again.selected, again.drops()) == (1, 1, [], 0)
    assert asked_lines(counts) == asked_before
    assert len(dropped_of(out)) == 1


def test_a_rerun_over_a_staged_tier_asks_no_dropped_session_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The staging door's resume once paid for every dropped session again on every rerun, the report being the only list of them: with the sidecar as the cursor the rerun holds the dropped one done beside the kept three and drafts nothing."""

    root = tmp_path / "data" / "staging"
    root.parent.mkdir()
    records = [
        BuildRecord.model_validate_json(line)
        for line in RECORDS.read_bytes().splitlines()
    ]
    planted_tier(root, records)
    first_row = read_rows(root / "sources" / AGENT / SESSIONS_FILE, SESSIONS_TABLE)[0]
    counts = scripted(tmp_path, monkeypatch, weak_session(first_row.session_sha256))
    out = tmp_path / "records.jsonl"

    first = draft(options(out, paths=(root,), reading=STAGING))
    asked_before = asked_lines(counts)
    again = draft(options(out, paths=(root,), reading=STAGING))

    assert (first.sessions, len(first.kept), first.drops()) == (4, 3, 1)
    assert [line.source for line in dropped_of(out)] == [AGENT]
    assert (again.sessions, again.done, again.selected, again.kept) == (4, 4, [], [])
    assert asked_lines(counts) == asked_before


def test_the_limit_counts_after_the_skip_of_kept_and_dropped_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--limit caps what is left after the kept and the dropped are skipped: over a kept, b dropped and c untouched, a rerun under --limit 1 selects c alone rather than paying for b again."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "third"
    folder.mkdir()
    (folder / "three.jsonl").write_text(log_of(UPSTREAM_C, 1), encoding="utf-8")
    paths = (LOG_A, LOG_B, folder / "three.jsonl")
    scripted(tmp_path, monkeypatch, weak_session(SESSION_B))

    first = draft(options(out, paths=paths, limit=2))
    again = draft(options(out, paths=paths, limit=1))

    assert (first.selected, first.kept, first.drops()) == (
        [UPSTREAM_A, UPSTREAM_B],
        [UPSTREAM_A],
        1,
    )
    assert (again.done, again.selected, again.kept) == (2, [UPSTREAM_C], [UPSTREAM_C])


def test_a_malformed_sidecar_line_is_refused_by_its_place_and_line_under_the_logs_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar line that is no JSON is refused on the rerun before any call by the sidecar's place and the line's number, never its text, under the logs door too, since every door reads the sidecar on resume."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    draft(options(out, paths=(LOG_A,)))
    asked_before = asked_lines(counts)
    dropped_path(out).write_text("not json\n", encoding="utf-8")

    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=(LOG_A, LOG_B)))

    said = str(refusal.value)
    assert said.startswith("the drops beside records.jsonl: line 1: ")
    assert "not json" not in said
    assert asked_lines(counts) == asked_before


@pytest.mark.parametrize("status", [0, 200, 400, 408, 413, 429, 503])
def test_a_provider_refused_status_the_policy_asks_again_or_the_oversize_drop_owns_is_refused(
    status: int,
) -> None:
    """A stored provider-refused line settles a session for good, so a status the policy asks again (408, 429, every 5xx), one the oversize drop owns (400, 413) or one that is no refusal at all must be refused at construction, never stored."""

    with pytest.raises(ValidationError):
        ProviderRefused.model_validate({"status": status})


@pytest.mark.parametrize("status", [401, 403, 404, 422])
def test_a_provider_refused_status_is_a_4xx_the_policy_never_asks_again(
    status: int,
) -> None:
    """A 4xx the policy never retries is the provider's final word and is stored as such."""

    assert ProviderRefused.model_validate({"status": status}).status == status


def test_every_reason_record_of_the_union_names_a_member_of_the_closed_set_and_each_member_has_one_record() -> (
    None
):
    """The reason set and the union are two declarations of one thing: a reason record added without its name in DropReason, or a name without its record, would pass pydantic in silence until a report count or a sidecar line met it."""

    (union, *_) = typing.get_args(Drop)
    names = [member.model_fields["reason"].default for member in typing.get_args(union)]

    assert sorted(names) == sorted(typing.get_args(DropReason))
    assert len(set(names)) == len(names)

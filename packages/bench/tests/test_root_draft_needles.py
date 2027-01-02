"""The needle gate before every append, over the typed needle file.

An identifier met as a whole token in any string of a record, the hit dropped for a needle into
the sidecar and named by kind and id, never by value; the file's sha256 and the kinds read in the
report; a line that is no entry refused by its number and the fault's kind; the house leak
classes left to pack.
"""

import hashlib
import json
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pytest
from helpers.picks import HAYSTACK_1, UPSTREAM_1, picks_options
from helpers.picks import SOURCE as PICKS_SOURCE
from helpers.root_draft import (
    DATA,
    EXPECTED_RECORDS,
    LOG_A,
    LOG_B,
    MODELS_ARGV,
    QUERY_MARKERS,
    SESSION_A,
    SESSION_B,
    THINKING,
    UPSTREAM_A,
    UPSTREAM_B,
    UPSTREAM_C,
    dropped_of,
    hashed,
    identified,
    log_of,
    needle_file,
    needle_id,
    options,
    query_request,
    queues_of,
    records_of,
    scripted,
)
from helpers.store_tier import planted_tier
from pydantic import ValidationError

from thirdviewbench.arguments import NEEDLE_FILE, GivenFile
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.draft import candidates as draft_candidates
from thirdviewbench.data.build.draft import census as draft_census
from thirdviewbench.data.build.draft import run as draft_run
from thirdviewbench.data.build.draft import sidecar as draft_sidecar
from thirdviewbench.data.build.draft import writer as draft_writer
from thirdviewbench.data.build.draft.candidates import candidates_path
from thirdviewbench.data.build.draft.options import DoorError, Options
from thirdviewbench.data.build.draft.records import (
    CandidateRecord,
    Dropped,
    Failed,
    Needle,
    RefusedSession,
    Report,
    UnderStandard,
    Unmatched,
)
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import (
    Hit,
    dropped_path,
    gate,
    report_path,
)
from thirdviewbench.readers.needles import (
    IDENTIFIER_KINDS,
    KINDS,
    Entry,
    read_needles,
)

# Example needles of three kinds, values no real session carries: an address at the example zone, a handle with a composed letter (NFC), and a provenance phrase.
EMAIL = "ember.quill@example.com"
HANDLE = "zo\u00eb-quill"
PHRASE = "copied from the example run"

# An absolute path of the kind every coding session's tool calls carry, which is no needle.
ABSOLUTE_PATH = "/bin/bash -lc 'sed -n 1,20p /repo/alpha/parser.py'"

# The kinds read when --kinds is not given, as the report lists them.
DEFAULT_KINDS = list(IDENTIFIER_KINDS)

# Where a planted query's text sits in a record, as the refusal renderer locates it: the kept query's prompt under the trajectory, by declared names and the index alone.
PLACE = "trajectory.queries.0.prompt"


def planted(text: str) -> dict[str, object]:
    """Drafter a's queries reply for session b with the planted text inside a query that would otherwise be kept."""

    return {
        query_request(SESSION_B, "a"): {
            "json": {
                "queries": [
                    f"what did the run do with {text} {QUERY_MARKERS} [vec p1]",
                    f"another {QUERY_MARKERS} [vec p2]",
                ],
                "full_detail": f"all of it {QUERY_MARKERS} [vec p3]",
            }
        }
    }


def every_line(out: Path, err: str) -> str:
    """Every byte a run wrote or said: the records file, the candidates log, the sidecar, the report and stderr, as one text."""

    parts = [out, candidates_path(out), dropped_path(out), report_path(out)]

    return err + "".join(p.read_text(encoding="utf-8") for p in parts if p.exists())


def entry_line(kind: str, value: str, id: str | None = None, **extra: str) -> str:
    """One JSON line of a needle file as written: the derived id unless another is given, and any extra field."""

    record = {"id": needle_id(kind, value) if id is None else id, "kind": kind}

    return json.dumps({**record, "value": value, **extra})


def test_a_record_carrying_an_identifier_as_a_whole_token_is_dropped_for_a_needle_named_by_kind_and_id_and_nothing_of_the_value_reaches_any_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A kept query that carries the example address would reach the records file: the gate drops the session for a needle instead.

    One sidecar line under its identity naming the needle by kind and id and the place it was
    met, no records line, no candidate line, and not a byte of the value or the file's name in
    the records file, the candidates log, the sidecar, the report or stderr.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, planted(EMAIL))
    needles = needle_file(tmp_path, ("email", EMAIL), ("handle", HANDLE))

    report = draft(options(out, paths=(LOG_A, LOG_B), needles=needles))

    err = capsys.readouterr().err
    drop = Needle(kind="email", id=needle_id("email", EMAIL), place=PLACE)
    assert [record.source_id for record in records_of(out)] == [UPSTREAM_A]
    assert dropped_of(out) == [
        Dropped(
            source=identified("reader"),
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            drop=drop,
        )
    ]
    assert report.dropped == {"reader": {"needle": 1}}
    assert f"session {SESSION_B}: dropped, {drop.words}" in err
    assert drop.words == f"needle, email {needle_id('email', EMAIL)} at {PLACE}"
    assert EMAIL not in every_line(out, err)
    assert "needles.jsonl" not in every_line(out, err)
    assert SESSION_B not in candidates_path(out).read_text(encoding="utf-8")


# The hand-written records root build's own writer stages a tier from, and the agentic source among them, first in the tier's listing, with the chat source's one session beside it.
RECORDS = DATA.parent / "root-build" / "records.jsonl"
AGENT = "example-agent"
CHAT_UPSTREAM = "chat-0001"
AGENT_UPSTREAMS = ("run-0001", "run-0002")


@dataclass(frozen=True)
class Planted:
    """One door's two runs with an identity the needle file names.

    Attributes:
        first: the first run's options.
        again: the rerun's options over the same input, a copy of the dropped session's log under another source id walking first where the door walks logs.
        planted: the identity the file names, the source's name or a session's source id.
        control: an identity the file does not name, which the same read must find in the writes.
        refuses: whether the run ends refusing the picks' figures, the picks door's end once a pick dropped.
    """

    first: Options
    again: Options
    planted: str
    control: str
    refuses: bool = False


def copied_first(tmp_path: Path) -> Path:
    """A copy of session b's log under session c's source id, in a folder a rerun walks first."""

    copy = tmp_path / "copy"
    copy.mkdir()
    path = copy / "two.jsonl"
    path.write_text(
        LOG_B.read_text(encoding="utf-8").replace(UPSTREAM_B, UPSTREAM_C),
        encoding="utf-8",
    )

    return path


def planted_door(tmp_path: Path, out: Path, door: str, identity: str) -> Planted:
    """The door's two runs with the planted identity: the logs and queues doors over the two hand-written logs under the source reader, the staging door over the hand-written root-build records, the picks door over the pinned survey."""

    if door in ("logs", "queues"):
        planted = "reader" if identity == "source" else UPSTREAM_B
        needles = needle_file(tmp_path, ("handle", planted))
        queues = None
        if door == "queues":
            bucket = ("personal", "coding", 2, [SESSION_A, SESSION_B])
            queues = queues_of(tmp_path, [bucket])
        first = options(out, paths=(LOG_A, LOG_B), needles=needles, queues=queues)
        again = options(
            out,
            paths=(copied_first(tmp_path), LOG_A, LOG_B),
            needles=needles,
            queues=queues,
        )

        return Planted(first, again, planted, UPSTREAM_A)

    if door == "staged":
        root = tmp_path / "data" / "staging"
        root.parent.mkdir()
        records = [
            BuildRecord.model_validate_json(line)
            for line in RECORDS.read_bytes().splitlines()
        ]
        planted_tier(root, records)
        planted, control = (
            (AGENT, CHAT_UPSTREAM) if identity == "source" else AGENT_UPSTREAMS
        )
        needles = needle_file(tmp_path, ("handle", planted))
        given = options(out, paths=(root,), reading=Reading("staging"), needles=needles)

        return Planted(given, given, planted, control)

    planted, control = (
        (PICKS_SOURCE, UPSTREAM_1) if identity == "source" else (UPSTREAM_1, HAYSTACK_1)
    )
    needles = needle_file(tmp_path, ("handle", planted))
    given = picks_options(tmp_path, out, needles=needles)

    return Planted(given, given, planted, control, refuses=True)


def refusing(refuses: bool) -> AbstractContextManager[object]:
    """The picks door's end once a pick dropped, a refusal of the figures after the report is written; nothing under the other doors."""

    if refuses:
        return pytest.raises(ValueError, match="do not add up to the picks")

    return nullcontext()


def observing(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Every write of the run's four files as it happens, in order: the records part and file, the candidates log and the sidecar through written_whole, the report through write_report; the bytes the test reads at every write."""

    seen: list[bytes] = []
    whole = draft_writer.written_whole

    def writing(file: IO[bytes], data: bytes) -> None:
        seen.append(bytes(data))
        whole(file, data)

    report_write = draft_run.write_report

    def reporting(out: GivenFile, report: Report) -> None:
        seen.append(report.model_dump_json().encode("utf-8"))
        report_write(out, report)

    for module in (draft_writer, draft_candidates, draft_sidecar):
        monkeypatch.setattr(module, "written_whole", writing)
    monkeypatch.setattr(draft_run, "write_report", reporting)

    return seen


def asked_lines(counts: Path) -> int:
    """The draft requests the stand-in has recorded so far."""

    ledger = counts / "drafts.jsonl"
    if not ledger.exists():
        return 0

    return len(ledger.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize("identity", ["source", "source_id"])
@pytest.mark.parametrize("door", ["logs", "queues", "staged", "picks"])
def test_an_identity_the_needle_file_names_reaches_no_write_of_any_surface_under_any_door(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    door: str,
    identity: str,
) -> None:
    """Under every door, a source name or a source id the needle file names reaches no write of the five surfaces at any write of either run, while an identity the file does not name is found by the same read.

    The surfaces: the records file, the candidates log, the sidecar, the report and stderr. The
    first run drops every session the identity names, each sidecar line carrying its sha256 in
    that field; the rerun, walking a copy of the dropped session's log under another upstream
    id first where the door walks logs, drafts nothing again and drops nothing twice.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    planted = planted_door(tmp_path, out, door, identity)
    if door == "picks":
        # The example source registered for this probe, so the plan line names the source rather than saying the unregistered words, and identity() there is held by the read of stderr.
        registered = (*draft_census.SOURCES, PICKS_SOURCE)
        monkeypatch.setattr(draft_census, "SOURCES", registered)
    value = planted.planted.encode("utf-8")
    seen = observing(monkeypatch)

    with refusing(planted.refuses):
        draft(planted.first)

    err = capsys.readouterr().err
    lines = dropped_of(out)
    asked = asked_lines(counts)
    assert seen and planted.control.encode("utf-8") in b"".join(seen)
    assert [data for data in seen if value in data] == []
    assert planted.planted not in every_line(out, err)
    assert lines and {getattr(line, identity) for line in lines} == {
        hashed(planted.planted)
    }

    seen.clear()
    with refusing(planted.refuses):
        draft(planted.again)

    err = capsys.readouterr().err
    assert seen and [data for data in seen if value in data] == []
    assert planted.planted not in every_line(out, err)
    assert (dropped_of(out), asked_lines(counts)) == (lines, asked)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Dropped(
            source="reader",
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            drop=UnderStandard(short="queries"),
        ),
        lambda: Unmatched(source="reader", session_sha256=SESSION_A),
        lambda: RefusedSession(source_id=UPSTREAM_B, reason="the session id is blank"),
        lambda: Failed(
            source_id=UPSTREAM_B, session_sha256=SESSION_B, error="e", scorers={}
        ),
    ],
    ids=["a sidecar line", "an unmatched item", "a refusal", "a failure"],
)
def test_a_record_naming_a_session_by_a_bare_str_is_refused_at_its_making(
    make: Callable[[], object],
) -> None:
    """A record that names a session by a source or a source id takes the name through identity() alone: a bare str at its making is refused, so no code path writes an identity the needle file was never asked about.

    The read-back of a line this door wrote accepts the text as it stands.
    """

    with pytest.raises(ValidationError, match="identity\\(\\) alone"):
        make()

    line = Dropped.model_validate_json(
        json.dumps(
            {
                "source": "reader",
                "source_id": UPSTREAM_B,
                "session_sha256": SESSION_B,
                "drop": {"reason": "under-standard", "short": "queries"},
            }
        )
    )
    assert (line.source, line.source_id) == ("reader", UPSTREAM_B)


@pytest.mark.parametrize("order", ["the copy walks first", "the original walks first"])
@pytest.mark.parametrize("planted", ["the source id", "an unrelated address"])
def test_an_answered_log_and_an_unanswered_copy_of_one_source_id_reconcile_whether_the_id_is_a_needle_or_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    order: str,
    planted: str,
) -> None:
    """The census keys a session by its identity as given, never as written: an unanswered copy of session b's log beside the answered one reconciles to one session in either walk order, its refusal dropped, whether b's id is a needle or not.

    With the id a needle the session is dropped for it and its id reaches no write; with an
    unrelated needle the session is kept. The rerun counts the session done, drafts nothing and
    lists no refusal. Before the fix the copy's refusal carried the written id into the census
    while the standing copy kept the text, so the copies never reconciled: the session was
    selected, dropped and listed unfit, and the rerun still listed it unfit.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    copy = tmp_path / "copy"
    copy.mkdir()
    unanswered = copy / "two.jsonl"
    unanswered.write_text(log_of(UPSTREAM_B, 1, content=THINKING), encoding="utf-8")
    needle = ("handle", UPSTREAM_B) if planted == "the source id" else ("email", EMAIL)
    needles = needle_file(tmp_path, needle)
    paths = (
        (unanswered, LOG_B) if order == "the copy walks first" else (LOG_B, unanswered)
    )
    seen = observing(monkeypatch)

    report = draft(options(out, paths=paths, needles=needles))
    err = capsys.readouterr().err
    asked = asked_lines(counts)
    again = draft(options(out, paths=paths, needles=needles))

    if planted == "the source id":
        assert (report.kept, report.dropped) == ([], {"reader": {"needle": 1}})
        assert [data for data in seen if UPSTREAM_B.encode("utf-8") in data] == []
        assert UPSTREAM_B not in every_line(out, err)
    else:
        assert (report.kept, report.dropped) == ([UPSTREAM_B], {})
    assert (report.sessions, report.unfit, report.refused_sessions) == (1, [], [])
    assert (again.sessions, again.done, again.selected, again.unfit) == (1, 1, [], [])
    assert asked_lines(counts) == asked


# Scripted replies too weak to keep: every drafter's queries under the floor in both rounds, so the session drops under the standard with every candidate drafted.
WEAK = {"json": {"queries": ["weak one", "weak two"], "full_detail": "weak all"}}


def under_standard(session: str) -> dict[str, object]:
    """Scripted replies that drop the session as under the standard."""

    return {
        query_request(session, drafter, round_number): WEAK
        for round_number in (0, 1)
        for drafter in "abc"
    }


def unmarked(text: str) -> dict[str, object]:
    """Drafter a's queries reply for session b with the planted text inside a query without the markers, which the scorers rate under the floor: the record never carries it, the candidates log would."""

    return {
        query_request(SESSION_B, "a"): {
            "json": {
                "queries": [
                    f"what did the run do with {text} [vec p1]",
                    f"another {QUERY_MARKERS} [vec p2]",
                ],
                "full_detail": f"all of it {QUERY_MARKERS} [vec p3]",
            }
        }
    }


def candidate_lines(out: Path) -> list[CandidateRecord]:
    """The candidates log's lines beside the records file, each as its record."""

    return [
        CandidateRecord.model_validate_json(line)
        for line in candidates_path(out).read_text(encoding="utf-8").splitlines()
    ]


def test_an_under_standard_drops_candidate_lines_carry_no_byte_of_a_source_id_the_needle_file_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session dropped under the standard writes every candidate it drafted, lines the record gate never sees: each names the session by the sha256 of its source id, as the sidecar does, so a source id that is a needle reaches no byte of the log.

    Before the fix the candidate lines copied the source id in clear, the one written surface
    the gate's promise did not cover.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, under_standard(SESSION_B))
    needles = needle_file(tmp_path, ("handle", UPSTREAM_B))

    report = draft(options(out, paths=(LOG_B,), needles=needles))

    err = capsys.readouterr().err
    lines = candidate_lines(out)
    assert report.dropped == {"reader": {"under-standard": 1}}
    assert lines and {line.source_id for line in lines} == {hashed(UPSTREAM_B)}
    assert UPSTREAM_B not in every_line(out, err)


def test_a_needle_in_a_candidate_under_the_floor_drops_the_session_and_reaches_no_line_of_the_candidates_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A candidate the scorers rate under the floor never reaches the record, so the record gate passes the session and the candidates log alone would carry its text: the gate runs over the candidate lines too, and the session is dropped for a needle.

    The drop is placed at the candidate's index and field, no candidate line and no records
    line of the session is written, and not a byte of the value reaches any written line.
    Before the fix the session was kept and the candidates log carried the value.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, unmarked(EMAIL))
    needles = needle_file(tmp_path, ("email", EMAIL), ("handle", HANDLE))

    report = draft(options(out, paths=(LOG_A, LOG_B), needles=needles))

    err = capsys.readouterr().err
    drop = Needle(kind="email", id=needle_id("email", EMAIL), place="candidates.0.text")
    assert [record.source_id for record in records_of(out)] == [UPSTREAM_A]
    assert [line.drop for line in dropped_of(out)] == [drop]
    assert (report.kept, report.dropped) == (
        [UPSTREAM_A],
        {"reader": {"needle": 1}},
    )
    assert {line.session_sha256 for line in candidate_lines(out)} == {SESSION_A}
    assert f"session {SESSION_B}: dropped, {drop.words}" in err
    assert EMAIL not in every_line(out, err)


@pytest.mark.parametrize(
    "text",
    [f"{EMAIL}munity", f"x{EMAIL}", ABSOLUTE_PATH],
    ids=["glued after", "glued before", "an absolute path"],
)
def test_the_same_letters_inside_a_longer_token_or_an_absolute_path_are_no_hit_and_the_session_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """An identifier is met as a whole token: the address glued to a Latin letter at either edge is no hit, and a shell command with absolute paths, the house leak class pack scans for, passes the gate; the session is kept with the text in its record."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, planted(text))
    needles = needle_file(tmp_path, ("email", EMAIL), ("handle", HANDLE))

    report = draft(options(out, paths=(LOG_A, LOG_B), needles=needles))

    assert report.kept == [UPSTREAM_A, UPSTREAM_B]
    assert report.dropped == {}
    assert text in out.read_text(encoding="utf-8")
    assert dropped_of(out) == []


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        (EMAIL.upper(), "email", EMAIL),
        ("zoe\u0308-quill", "handle", HANDLE),
        (f"q=author%3A{EMAIL}", "email", EMAIL),
        (f"login:\\n{EMAIL}", "email", EMAIL),
    ],
    ids=[
        "another case",
        "decomposed",
        "percent-encoded separator",
        "escaped separator",
    ],
)
def test_a_case_an_nfc_and_a_decoded_variant_of_an_identifier_are_met(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    kind: str,
    value: str,
) -> None:
    """The match is case-insensitive in NFC and reads the text as decoded beside as written.

    The address in capitals, the handle with its letter decomposed, and the address behind a
    percent-encoded or an escaped separator, glue as written, are each met and named by kind
    and id.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, planted(text))
    needles = needle_file(tmp_path, ("email", EMAIL), ("handle", HANDLE))

    report = draft(options(out, paths=(LOG_A, LOG_B), needles=needles))

    assert report.dropped == {"reader": {"needle": 1}}
    assert [line.drop.model_dump() for line in dropped_of(out)] == [
        {"reason": "needle", "kind": kind, "id": needle_id(kind, value), "place": PLACE}
    ]
    assert value not in out.read_text(encoding="utf-8")


def test_kinds_narrows_the_kinds_read_and_a_resume_under_other_kinds_is_a_new_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate reads the identifier kinds unless --kinds names others.

    A provenance phrase in a kept query passes under the default and is dropped under --kinds
    provenance, each run's report naming the kinds read beside the file's hash, and a resume
    under other kinds is refused as a new --out.
    """

    scripted(tmp_path, monkeypatch, planted(PHRASE))
    needles = needle_file(tmp_path, ("email", EMAIL), ("provenance", PHRASE))
    identifiers = tmp_path / "identifiers.jsonl"
    phrases = tmp_path / "phrases.jsonl"

    passing = draft(options(identifiers, paths=(LOG_A, LOG_B), needles=needles))
    dropping = draft(
        options(
            phrases,
            paths=(LOG_A, LOG_B),
            needles=needles,
            needle_kinds=frozenset({"provenance"}),
        )
    )

    assert (passing.kept, passing.dropped) == ([UPSTREAM_A, UPSTREAM_B], {})
    assert passing.settings.needle_kinds == DEFAULT_KINDS
    assert (dropping.kept, dropping.dropped) == (
        [UPSTREAM_A],
        {"reader": {"needle": 1}},
    )
    assert dropping.settings.needle_kinds == ["provenance"]
    assert [line.drop.model_dump() for line in dropped_of(phrases)] == [
        {
            "reason": "needle",
            "kind": "provenance",
            "id": needle_id("provenance", PHRASE),
            "place": PLACE,
        }
    ]
    assert passing.settings.needles == dropping.settings.needles
    with pytest.raises(ValueError) as refusal:
        draft(
            options(
                identifiers,
                paths=(LOG_A, LOG_B),
                needles=needles,
                needle_kinds=frozenset({"provenance"}),
            )
        )
    assert str(refusal.value) == (
        "the report beside identifiers.jsonl says the records were drafted under other "
        "settings, needle_kinds: another setting is a new --out"
    )


def test_the_kinds_need_a_needle_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--kinds narrows what a needle file gives the gate: without the file there is nothing to narrow, so the options refuse the flag by name as a door rule, and the command ends on that line as its usage error, exit 2, never a traceback."""

    out = tmp_path / "records.jsonl"

    with pytest.raises(DoorError) as refusal:
        options(out, needle_kinds=frozenset({"email"}))
    with pytest.raises(SystemExit) as ended:
        args = build_parser().parse_args(draft_argv(out, "--kinds", "email"))
        args.run(args)

    assert str(refusal.value) == "--kinds needs --needles"
    assert ended.value.code == 2
    assert "--kinds needs --needles" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "kind", "value", "place"),
    [
        (
            {"command": "git log", "cwd": f"/home/{HANDLE}"},
            "handle",
            HANDLE,
            "messages.1.tool_calls.0.arguments key 2 of 2",
        ),
        (
            {"args": ["--author", EMAIL]},
            "email",
            EMAIL,
            "messages.1.tool_calls.0.arguments key 1 of 1, 1",
        ),
        (
            {EMAIL: "the key itself"},
            "email",
            EMAIL,
            "messages.1.tool_calls.0.arguments",
        ),
    ],
    ids=["a mapping value", "a value in a nested list", "a mapping key"],
)
def test_a_hit_inside_a_tool_calls_arguments_is_placed_by_position_never_by_the_key(
    tmp_path: Path,
    arguments: dict[str, object],
    kind: str,
    value: str,
    place: str,
) -> None:
    """The gate's place is the refusal renderer's own-place form, so no text of the record reaches the Hit.

    A key a record wrote prints by its position among the mapping's keys, a nested list by its
    index, and a needle standing as the key itself by the mapping's place.

    Before the fix the walk's parts were handed to the renderer as pydantic's labelled location,
    which read a data key as a union's label and printed `an unexpected key` for every key alike.
    """

    needles = read_needles(
        needle_file(tmp_path, ("email", EMAIL), ("handle", HANDLE)), IDENTIFIER_KINDS
    )
    record = BuildRecord.model_validate_json(EXPECTED_RECORDS.splitlines()[0])
    message = record.messages[1]
    call = message.tool_calls[0].model_copy(update={"arguments": arguments})
    messages = [
        *record.messages[:1],
        message.model_copy(update={"tool_calls": [call]}),
        *record.messages[2:],
    ]

    hit = gate(record.model_copy(update={"messages": messages}), needles)

    assert hit == Hit(kind=kind, id=needle_id(kind, value), place=place)
    assert value not in place


def test_a_run_with_no_hit_writes_the_same_records_with_and_without_a_needle_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A needle file naming nothing any record carries changes no written line: the records file is byte for byte the one a run without the file writes, and the report carries the file's sha256 and the kinds read and nothing else of it."""

    scripted(tmp_path, monkeypatch, {})
    plain = tmp_path / "plain.jsonl"
    gated = tmp_path / "gated.jsonl"
    path = needle_file(tmp_path, ("email", EMAIL), ("handle", HANDLE))

    draft(options(plain, paths=(LOG_A,)))
    report = draft(options(gated, paths=(LOG_A,), needles=path))

    assert gated.read_bytes() == plain.read_bytes()
    assert report.settings.needles == hashlib.sha256(path.read_bytes()).hexdigest()
    document = json.loads(report_path(gated).read_text(encoding="utf-8"))
    assert document["settings"]["needles"] == report.settings.needles
    assert document["settings"]["needle_kinds"] == DEFAULT_KINDS
    assert "needles.jsonl" not in json.dumps(document)
    assert EMAIL not in json.dumps(document) and HANDLE not in json.dumps(document)
    assert dropped_of(gated) == []


def test_another_needle_file_on_the_rerun_is_a_new_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The needle file is a setting the resume holds equal, so no records file ever holds a line its needle file would refuse: another file, by its bytes, is refused as a new --out naming the setting."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    draft(options(out, paths=(LOG_A,), needles=needle_file(tmp_path, ("email", EMAIL))))

    other = tmp_path / "other.jsonl"
    other.write_text(entry_line("handle", HANDLE) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=(LOG_A,), needles=other))

    assert str(refusal.value) == (
        "the report beside records.jsonl says the records were drafted under other "
        "settings, needles: another setting is a new --out"
    )


def test_a_needle_file_is_read_by_its_entries_of_the_kinds_read_and_named_by_its_hash_alone(
    tmp_path: Path,
) -> None:
    """The file's lines are the entries, each with the id its kind and value derive to, a blank line none; the kinds read narrow them in file order and by kind; and the record of the file is the sha256 of its bytes."""

    path = needle_file(
        tmp_path, ("email", EMAIL), ("provenance", PHRASE), ("handle", HANDLE)
    )
    email = Entry(needle_id("email", EMAIL), "email", EMAIL)
    handle = Entry(needle_id("handle", HANDLE), "handle", HANDLE)
    phrase = Entry(needle_id("provenance", PHRASE), "provenance", PHRASE)

    identifiers = read_needles(path, IDENTIFIER_KINDS)
    phrases = read_needles(path, frozenset({"provenance"}))

    assert identifiers.entries == (email, handle)
    assert identifiers.by_kind == {
        "name": (),
        "email": (email,),
        "handle": (handle,),
        "path": (),
        "host": (),
    }
    assert identifiers.kinds == frozenset(IDENTIFIER_KINDS)
    assert identifiers.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert phrases.entries == (phrase,)
    assert phrases.sha256 == identifiers.sha256
    assert email.id == hashlib.sha256(b"email\n" + EMAIL.encode()).hexdigest()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([EMAIL], "line 3: not a needle entry: not a JSON object"),
        (
            [entry_line("email", EMAIL, id="0123456789ab")],
            "line 3: not a needle entry: carries an id that is not its kind and value's",
        ),
        (
            [entry_line("phone", "0100 555 0100")],
            f"line 3: not a needle entry: names no kind of {', '.join(KINDS)}",
        ),
        (
            [entry_line("email", EMAIL, note="an aside")],
            "line 3: not a needle entry: carries a field no entry has",
        ),
        ([entry_line("handle", HANDLE)], "line 3: not a needle entry: repeats line 1"),
        (['["email"]'], "line 3: not a needle entry: not a JSON object"),
    ],
    ids=[
        "a plain line, the old form",
        "a wrong id",
        "a kind outside the seven",
        "a stray field",
        "a repeated entry",
        "a JSON array",
    ],
)
def test_a_line_that_is_no_entry_is_refused_by_its_number_and_the_faults_kind_never_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: list[str], expected: str
) -> None:
    """The first line that is no entry ends the run before any call, said by the flag, the line's number and the fault's kind: a plain text line, the old one-text-per-line form, is no JSON object, and no word of the line reaches the refusal."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    path = needle_file(tmp_path, ("handle", HANDLE), raw=raw)

    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=(LOG_A,), needles=path))

    assert str(refusal.value) == f"--needles: {expected}"
    assert EMAIL not in str(refusal.value) and "phone" not in str(refusal.value)
    assert not out.exists()


def test_a_file_with_no_entry_of_the_kinds_read_is_refused_since_it_would_gate_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A needle file whose entries are all of other kinds than the ones read leaves the gate nothing to match: refused by the flag, so a run never believes itself gated by an empty set."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    path = needle_file(tmp_path, ("provenance", PHRASE))

    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=(LOG_A,), needles=path))

    assert str(refusal.value) == "--needles: no entry of the kinds read"


def test_the_needle_file_is_read_once_so_the_reports_hash_vouches_for_the_entries_the_gate_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The needle file is read once, during preparation, for both the report's hash and the gate: a file replaced after the read changes neither, so the planted address still drops the session and the report names the bytes the gate used.

    Before the fix the file was read twice, for the hash at the settings and for the entries at
    the first call, so a file replaced between the two let the needle reach the records file
    under the original hash.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, planted(EMAIL))
    path = needle_file(tmp_path, ("email", EMAIL))
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    census_of = draft_census.census_of

    def replacing(*args: object, **kwargs: object) -> object:
        path.write_text(entry_line("handle", HANDLE) + "\n", encoding="utf-8")
        return census_of(*args, **kwargs)

    monkeypatch.setattr(draft_census, "census_of", replacing)

    report = draft(options(out, paths=(LOG_A, LOG_B), needles=path))

    assert [record.source_id for record in records_of(out)] == [UPSTREAM_A]
    assert report.dropped == {"reader": {"needle": 1}}
    assert report.settings.needles == original
    assert EMAIL not in out.read_text(encoding="utf-8")


def draft_argv(out: Path, *flags: str) -> list[str]:
    """A root draft command line over the hand-written logs, dry, with any flags after the models."""

    return [
        "root",
        "draft",
        str(LOG_A),
        "--out",
        str(out),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
        "--dry-run",
        *flags,
    ]


def test_the_flags_default_is_the_file_the_pointer_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--needles given names its file; absent, the parser takes the file NEEDLE_FILE names, none when the variable is unset or empty, so a run under the fleet's pointer gates without a flag."""

    out = tmp_path / "records.jsonl"
    pointed = needle_file(tmp_path, ("email", EMAIL))
    given = tmp_path / "given.jsonl"
    given.write_text(entry_line("handle", HANDLE) + "\n", encoding="utf-8")

    unset = build_parser().parse_args(draft_argv(out))
    monkeypatch.setenv(NEEDLE_FILE, str(pointed))
    by_pointer = build_parser().parse_args(draft_argv(out))
    by_flag = build_parser().parse_args(draft_argv(out, "--needles", str(given)))
    monkeypatch.setenv(NEEDLE_FILE, "")
    empty = build_parser().parse_args(draft_argv(out))

    assert (unset.needles, by_pointer.needles, by_flag.needles, empty.needles) == (
        None,
        pointed,
        given,
        None,
    )
    assert (unset.kinds, by_pointer.kinds) == (None, None)


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        ([], "NEEDLE_FILE: not a file"),
        (
            ["--kinds", "email,phone"],
            "--kinds: kind 2 is none of name, email, handle, path, host, provenance, figure",
        ),
        (["--kinds", "email,email"], "--kinds: a kind is named twice"),
    ],
    ids=["the pointer names no file", "a kind outside the seven", "a kind twice"],
)
def test_the_parser_refuses_a_pointer_naming_no_file_and_the_kinds_by_position_never_by_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    said: str,
) -> None:
    """The parser ends the command, exit 2, on NEEDLE_FILE naming no file, said by the variable and the kind, and on --kinds naming a kind outside the seven or one twice, said by position; the text given never reaches stderr."""

    out = tmp_path / "records.jsonl"
    monkeypatch.setenv(NEEDLE_FILE, str(tmp_path / "absent.jsonl"))

    with pytest.raises(SystemExit) as refusal:
        build_parser().parse_args(draft_argv(out, *flags))

    err = capsys.readouterr().err
    assert refusal.value.code == 2
    assert said in err
    assert "phone" not in err and "absent.jsonl" not in err


def test_kinds_reaches_the_options_as_the_set_of_kinds_read(tmp_path: Path) -> None:
    """--kinds on the line is the set of kinds the options carry, whatever the order typed, and absent it is None, so the options read the identifier kinds."""

    out = tmp_path / "records.jsonl"
    path = needle_file(tmp_path, ("email", EMAIL))

    args = build_parser().parse_args(
        draft_argv(out, "--needles", str(path), "--kinds", "provenance,email")
    )

    assert args.kinds == frozenset({"email", "provenance"})

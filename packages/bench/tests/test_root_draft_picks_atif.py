"""The picks door over the survey's atif store: a picks folder holding the survey's atif folder, or --picks-atif naming one, writes every pick from the store and opens no row of the source.

The pinned example issues' survey and its store through the helpers' disk route; the scan over
the same picks is test_root_draft_picks_run.py's, and the two doors are held to one record here.
"""

import hashlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import RETRY
from helpers.picks import (
    HAY_RUN_1,
    HAY_RUN_2,
    HAYSTACK_1,
    HAYSTACK_2,
    LICENSE,
    RUN_1,
    RUN_2,
    SOURCE,
    UPSTREAM_1,
    UPSTREAM_2,
    document_of,
    index_of,
    picked_lines,
    picks_input,
    picks_options,
    rows_path,
    stored,
    surveyed,
)
from helpers.root_draft import (
    EXPECTED_REPORT,
    FORBIDDEN_SCRIPTS,
    LOGS,
    identified,
    records_of,
)

from thirdviewbench.arguments import GivenFile, GivenFolder, Resolved
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.atif import NAMESPACE
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.data.audit.call.retry import Notice
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.input import (
    RefusedSession,
    Session,
    pick_sessions,
    read_picks,
)
from thirdviewbench.data.build.draft.options import (
    STORE_LINE,
    Options,
)
from thirdviewbench.data.build.draft.records import PickTally, Report
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.survey.outputs.atif_store import FOLDER, INDEX, SUFFIX
from thirdviewbench.data.survey.outputs.outputs import SHORTLIST, SUMMARIES
from thirdviewbench.data.survey.sources.formats import atif

# A word planted in a rewritten document, which no line of stderr, the report or the records may carry.
PLANTED = "plantedword7731"

# The line the scan says for a location it could not read, which a run from the store never says.
SCAN_LINE = re.compile(r"^picks: location \d+ of \d+", re.MULTILINE)


def index_hash(store: Path) -> str:
    """The store's identity as the report carries it: the sha256 of the index's bytes."""

    return hashlib.sha256((store / INDEX).read_bytes()).hexdigest()


def roots_of(store: Path) -> list[atif.ReadTrajectory]:
    """Every document's root trajectory through the bench's reader."""

    return [
        atif.root_of(
            atif.document_in(
                (store / f"{line.hash}{SUFFIX}").read_bytes(), SOURCE, "document"
            ),
            SOURCE,
            "document",
        )
        for line in index_of(store)
    ]


def with_slot(document: Path, **fields: object) -> str:
    """The document's text with the trajectory's bench slot fields replaced, the rest as written."""

    lines = document.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["trajectory"]["extensions"][NAMESPACE].update(fields)
    lines[1] = json.dumps(record, separators=(",", ":"))

    return "".join(line + "\n" for line in lines)


def without_model(folder: Path, source_id: str, raw_session_sha256: str) -> None:
    """The survey's shortlist pick and summary line of the run with session_model null, as a source recording no model writes them, so the pick's identity names none."""

    shortlist_path = folder / SHORTLIST
    shortlist = json.loads(shortlist_path.read_text(encoding="utf-8"))
    for candidates in (
        shortlist["trajectory_candidates"],
        shortlist["haystack_candidates"],
    ):
        for pick in candidates["picks"]:
            if pick["raw_session_sha256"] == raw_session_sha256:
                pick["session_model"] = None
    shortlist_path.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")
    summaries_path = folder / SUMMARIES
    summaries = []
    for line in summaries_path.read_text(encoding="utf-8").splitlines():
        summary = json.loads(line)
        if summary["source_id"] == source_id:
            summary["session_model"] = None
        summaries.append(json.dumps(summary, separators=(",", ":")))
    summaries_path.write_text(
        "".join(line + "\n" for line in summaries), encoding="utf-8"
    )


def with_planted_text(document: Path) -> str:
    """The document's text with the planted word added to its first step's text, so its messages hash to another id."""

    lines = document.read_text(encoding="utf-8").splitlines()
    step = json.loads(lines[2])
    (part,) = step["step"]["content"]
    part["text"] = f"{part['text']} {PLANTED}"
    lines[2] = json.dumps(step, separators=(",", ":"))

    return "".join(line + "\n" for line in lines)


def renamed_to_its_hash(store: Path, document: Path, text: str) -> None:
    """The document written again as `text` under the name its bytes hash to, the index line moved with it: a store that agrees with itself and disagrees with the survey's summaries."""

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document.unlink()
    (store / f"{digest}{SUFFIX}").write_text(text, encoding="utf-8")
    old = document.name.removesuffix(SUFFIX)
    index = (store / INDEX).read_text(encoding="utf-8").replace(old, digest)
    (store / INDEX).write_text(index, encoding="utf-8")


def store_of(given: Options) -> Path:
    """The staged store the options' picks folder holds."""

    assert given.picks is not None

    return given.picks.folder.path / FOLDER


def shapes(handed: list[Session | RefusedSession]) -> list[tuple[object, ...]]:
    """Each session's fields but the run's companion path, by source id: what the two doors must agree on."""

    sessions = sorted(
        (s for s in handed if isinstance(s, Session)), key=lambda s: s.run.source_id
    )

    return [
        (
            s.id,
            s.source,
            s.run.model_dump(exclude={"companion_path"}),
            s.tokens,
            s.drafted,
            s.picked,
        )
        for s in sessions
    ]


def lines_sorted(out: Path) -> list[str]:
    """The records file's lines by the source id each carries, so two doors' orders compare."""

    return sorted(
        out.read_text(encoding="utf-8").splitlines(),
        key=lambda line: str(json.loads(line)["source_id"]),
    )


@pytest.mark.parametrize(
    "sessions_only", [False, True], ids=["drafted", "sessions-only"]
)
def test_a_folder_with_the_store_writes_every_pick_from_it_and_opens_no_row_of_the_source(
    sessions_only: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the survey's atif folder under --picks, every pick is written from the store while the source's one file is gone: no location is read, the report's picks settings carry the index's hash beside the revision, and the plan says the door.

    Before, the door scanned the source's row groups alone: with the file gone every pick was
    refused as not found at the revision, and the settings knew no store.
    """

    out = tmp_path / "records.jsonl"
    changes = (
        {"sessions_only": True, "scripts": FORBIDDEN_SCRIPTS} if sessions_only else {}
    )
    given = picks_options(tmp_path, out, store=True, **changes)
    rows_path(given.picks.sources[SOURCE]).unlink()

    report = draft(given)

    err = capsys.readouterr().err
    kept, stacked = [UPSTREAM_1, UPSTREAM_2], [HAYSTACK_1, HAYSTACK_2]
    if sessions_only:
        kept, stacked = [], [UPSTREAM_1, UPSTREAM_2, HAYSTACK_1, HAYSTACK_2]
    assert (report.kept, report.stacked) == (kept, stacked)
    assert report.unfit == []
    assert sorted(r.source_id for r in records_of(out)) == [
        HAYSTACK_1,
        UPSTREAM_1,
        HAYSTACK_2,
        UPSTREAM_2,
    ]
    assert report.settings.picks is not None
    assert report.settings.picks.atif_index == index_hash(store_of(given))
    assert STORE_LINE in err.splitlines()
    assert SCAN_LINE.search(err) is None


def test_a_folder_without_the_store_takes_the_scan_and_the_settings_name_no_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A picks folder without an atif folder scans the source as before: with the source's file gone every pick is not found at the revision, the scan's line names the location, and the settings carry no index hash."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS)
    rows_path(given.picks.sources[SOURCE]).unlink()

    report = draft(given)

    err = capsys.readouterr().err
    assert [(r.source_id, r.reason) for r in report.unfit] == [
        (UPSTREAM_1, "not found at the revision"),
        (UPSTREAM_2, "not found at the revision"),
        (HAYSTACK_1, "not found at the revision"),
        (HAYSTACK_2, "not found at the revision"),
    ]
    assert report.settings.picks is not None
    assert report.settings.picks.atif_index is None
    assert STORE_LINE not in err.splitlines()
    assert SCAN_LINE.search(err) is not None


@pytest.mark.parametrize(
    "sessions_only", [False, True], ids=["drafted", "sessions-only"]
)
def test_the_record_from_the_store_is_the_scans_record_byte_for_byte(
    sessions_only: bool, tmp_path: Path
) -> None:
    """One pick written through the two doors is one line: the records of a run from the store equal the records of the scan byte for byte, by source id, and the two reports differ in the index hash alone among the picks settings."""

    changes = (
        {"sessions_only": True, "scripts": FORBIDDEN_SCRIPTS} if sessions_only else {}
    )
    scan_out = tmp_path / "scan" / "records.jsonl"
    store_out = tmp_path / "store" / "records.jsonl"
    scan_out.parent.mkdir()
    store_out.parent.mkdir()
    scanned = picks_options(scan_out.parent, scan_out, **changes)
    kept = picks_options(store_out.parent, store_out, store=True, **changes)

    scan_report = draft(scanned)
    store_report = draft(kept)

    assert lines_sorted(store_out) == lines_sorted(scan_out)
    assert len(lines_sorted(store_out)) == 4
    assert scan_report.settings.picks is not None
    assert store_report.settings.picks is not None
    assert store_report.settings.picks.atif_index == index_hash(store_of(kept))
    assert scan_report.settings.picks == store_report.settings.picks.model_copy(
        update={"atif_index": None}
    )


@pytest.mark.parametrize(
    ("source", "model_none"),
    [("dr-tulu", False), ("posttrainbench", False), ("thoughttrace", True)],
    ids=["a declared model", "a companion turn", "a chat source declaring no model"],
)
def test_the_store_hands_back_the_scans_session_for_a_declared_model_and_a_rebuilt_turn(
    source: str, model_none: bool, tmp_path: Path
) -> None:
    """Over a source whose rows name no model and one whose opening turn is the companion's, the store's sessions equal the scan's: the id, the run with the summary's session model and the rebuilt turn's provenance, the count and the provenance record.

    The companion path, which no record carries, is the scan's alone.

    Dr. Tulu's documents carry no session model, since the survey writes the run before the
    registry's declared model reaches the summary: the door takes the pick's, the summary's
    declared one, as the scan takes the registry's. ThoughtTrace is a chat source whose registry
    declares none: its picks are drafted with the model null through either door, never refused.
    """

    (tmp_path / "scan").mkdir()
    (tmp_path / "store").mkdir()
    scan_folder, staged = surveyed(tmp_path / "scan", None, source)
    store_folder, _ = surveyed(tmp_path / "store", None, source)
    stored(store_folder, source)
    counter = counter_of("words", 1)

    scanned = list(
        pick_sessions(
            read_picks(picks_input(tmp_path / "scan", scan_folder, staged)),
            RETRY,
            (),
            counter,
            settled=set(),
        )
    )
    kept = list(
        pick_sessions(
            read_picks(picks_input(tmp_path / "store", store_folder, staged)),
            RETRY,
            (),
            counter,
            settled=set(),
        )
    )

    # The scan's reads may say a line, which comes as a notice in the walk's order; the store reads no row and says none.
    notices = [s for s in scanned if isinstance(s, Notice)]
    scanned = [s for s in scanned if not isinstance(s, Notice)]
    assert all(n.said.startswith("picks: ") for n in notices)
    assert all(isinstance(s, Session) for s in [*scanned, *kept])
    assert shapes(kept) == shapes(scanned)
    assert len(kept) > 0
    models = {s.run.session_model for s in kept}
    stored_models = {
        atif.trajectory_slot(root, source, "document").session_model
        for root in roots_of(store_folder / FOLDER)
    }
    assert (models == {None}) == model_none
    assert (stored_models == {None}) == (source in {"dr-tulu", "thoughttrace"})
    assert any(m.provenance == "rebuilt" for s in kept for m in s.run.messages) == (
        source == "posttrainbench"
    )


def test_a_document_with_other_bytes_than_its_name_is_refused_as_changed_by_position_and_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A document rewritten under its name is refused: the pick is changed since the survey by its run id, said by its position among the picks and the kind, the other three written.

    The planted word reaches no line of stderr, the report or the records.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    document = document_of(store, UPSTREAM_2)
    document.write_text(with_planted_text(document), encoding="utf-8")

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_2),
            reason="changed since the survey",
            raw_session_sha256=RUN_2,
            pick="trajectory",
        )
    ]
    assert sorted(report.stacked) == sorted([UPSTREAM_1, HAYSTACK_1, HAYSTACK_2])
    assert "picks: pick 2 of 4: the document hashes to another name than its own" in err
    assert PLANTED not in err
    assert PLANTED not in report.model_dump_json()
    assert PLANTED not in out.read_text(encoding="utf-8")
    assert document.name.removesuffix(SUFFIX) not in err
    assert str(store) not in err


def test_a_document_whose_messages_hash_to_another_id_is_refused_as_changed_by_position_and_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A store that agrees with itself and not with the survey, a document rewritten under the name its bytes hash to and its index line moved, is refused by the survey's hash: the pick's messages hash to another id than its run id, by position and kind.

    Nothing of the document is said.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    document = document_of(store, HAYSTACK_1)
    renamed_to_its_hash(store, document, with_planted_text(document))

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="changed since the survey",
            raw_session_sha256=HAY_RUN_1,
            pick="haystack",
        )
    ]
    assert sorted(report.stacked) == sorted([UPSTREAM_1, UPSTREAM_2, HAYSTACK_2])
    assert (
        "picks: pick 3 of 4: the messages hash to another id than the pick's run id"
        in err
    )
    assert PLANTED not in err
    assert PLANTED not in report.model_dump_json()
    assert report.settings.picks is not None
    assert report.settings.picks.atif_index == index_hash(store)


def test_an_agentic_pick_naming_no_model_whose_document_names_none_is_refused_by_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An agentic pick with session_model null in the shortlist and the summaries, its document's slot naming none too: no declared model fills it, so the door refuses the pick by kind, as the scan refuses a run whose last reply names no model.

    The other three are written.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    store = store_of(given)
    without_model(given.picks.folder.path, HAYSTACK_1, HAY_RUN_1)
    document = document_of(store, HAYSTACK_1)
    renamed_to_its_hash(store, document, with_slot(document, session_model=None))

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="the last reply names no model",
            raw_session_sha256=HAY_RUN_1,
            pick="haystack",
        )
    ]
    assert sorted(report.stacked) == sorted([UPSTREAM_1, UPSTREAM_2, HAYSTACK_2])
    assert "picks: pick 3 of 4" not in err


def test_a_document_naming_another_source_id_than_the_pick_is_refused_as_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A document whose slot names another source id than its index line and the pick, its messages unchanged, is refused as changed since the survey by position and kind, as the scan's match holds a row to the pick's source id."""

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    document = document_of(store, HAYSTACK_1)
    renamed_to_its_hash(store, document, with_slot(document, source_id="run-9999"))

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="changed since the survey",
            raw_session_sha256=HAY_RUN_1,
            pick="haystack",
        )
    ]
    assert "picks: pick 3 of 4: another source id than the pick's" in err
    assert "run-9999" not in err
    assert "run-9999" not in out.read_text(encoding="utf-8")


def test_a_run_the_index_does_not_list_is_not_found_and_a_gone_document_is_said_by_position(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pick whose run the index does not list is not found at the revision; a pick whose document is gone is changed since the survey, the system's words said by position; the run goes on over the rest."""

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    index = [line for line in index_of(store) if line.source_id != UPSTREAM_1]
    (store / INDEX).write_text(
        "".join(line.model_dump_json() + "\n" for line in index), encoding="utf-8"
    )
    document_of(store, HAYSTACK_2).unlink()

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_1),
            reason="not found at the revision",
            raw_session_sha256=RUN_1,
            pick="trajectory",
        ),
        RefusedSession(
            source_id=identified(HAYSTACK_2),
            reason="changed since the survey",
            raw_session_sha256=HAY_RUN_2,
            pick="haystack",
        ),
    ]
    assert sorted(report.stacked) == sorted([UPSTREAM_2, HAYSTACK_1])
    assert "picks: pick 4 of 4: No such file or directory" in err
    assert "picks: pick 1 of 4" not in err
    assert str(store) not in err


def test_a_resume_reads_from_another_store_or_from_the_source_and_the_report_says_which(
    tmp_path: Path,
) -> None:
    """The store writes the line the scan writes, so the index's hash binds no resume: a resume over the same store, over the index grown by a line, and over the folder with the store gone each writes nothing anew and holds every line.

    Each report carries the store it read: the first index's hash, the grown index's hash, then
    None.

    A re-survey writes a new store beside new summaries, and the resume holds each line by its
    pick, as test_root_draft_picks_resume.py's resume pins have it over the scan.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    first = draft(given)
    assert first.settings.picks is not None
    before = out.read_bytes()

    again = draft(given)
    assert (again.done, again.stacked, out.read_bytes()) == (4, [], before)

    index = index_of(store)
    grown = index[0].model_copy(update={"position": len(index) + 1})
    with (store / INDEX).open("a", encoding="utf-8") as appended:
        appended.write(grown.model_dump_json() + "\n")
    regrown = draft(given)
    assert regrown.settings.picks is not None
    assert (regrown.done, regrown.stacked, out.read_bytes()) == (4, [], before)
    assert regrown.settings.picks.atif_index == index_hash(store)
    assert regrown.settings.picks.atif_index != first.settings.picks.atif_index

    shutil.rmtree(store)
    scanned = draft(given)
    assert scanned.settings.picks is not None
    assert (scanned.done, scanned.stacked, out.read_bytes()) == (4, [], before)
    assert scanned.settings.picks.atif_index is None


def test_a_run_listed_under_two_documents_takes_the_one_held_to_the_pick_and_a_bad_index_refuses_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An index listing one run under two documents, the first naming another session model: the first is passed over, said by position and kind, and the pick is written from the second, which holds to it.

    An index line that is no JSON refuses the run whole at the read, by the index's place as the
    folder was given and the line, before a line is written.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    store = store_of(given)
    document = document_of(store, HAYSTACK_1)
    other = with_slot(document, session_model="example-model-z")
    digest = hashlib.sha256(other.encode("utf-8")).hexdigest()
    (store / f"{digest}{SUFFIX}").write_text(other, encoding="utf-8")
    (line,) = [line for line in index_of(store) if line.source_id == HAYSTACK_1]
    index = (store / INDEX).read_text(encoding="utf-8")
    first = line.model_copy(update={"hash": digest}).model_dump_json()
    (store / INDEX).write_text(first + "\n" + index, encoding="utf-8")

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == []
    assert sorted(report.stacked) == sorted(
        [UPSTREAM_1, UPSTREAM_2, HAYSTACK_1, HAYSTACK_2]
    )
    assert [r.session_model for r in records_of(out) if r.source_id == HAYSTACK_1] == [
        "example-model-a"
    ]
    assert "picks: pick 3 of 4: another session model than the pick's" in err
    assert "example-model-z" not in out.read_text(encoding="utf-8")

    other_out = tmp_path / "other.jsonl"
    place = f"{given.picks.folder.given}/{FOLDER}/{INDEX}"
    (store / INDEX).write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{place}: line 1: ")):
        draft(replace(given, out=GivenFile(str(other_out), Resolved(other_out))))
    assert not other_out.exists()


@pytest.mark.parametrize(
    ("field", "value", "kind"),
    [
        ("source", "example-other", "another source than the shortlist's"),
        ("pillar", "research", "another pillar than the source's"),
    ],
    ids=["another source", "another pillar"],
)
def test_an_index_naming_another_source_or_pillar_refuses_the_run_whole_by_place_and_kind(
    field: str, value: str, kind: str, tmp_path: Path
) -> None:
    """An index whose line names another source than the shortlist's, or another pillar than the source's, is not this source's store: the run is refused whole at the read, by the index's place as given, the line and the kind, never the value.

    Nothing is written. Before, a store written under another source was drafted under the
    shortlist's, its records carrying the other source's facts.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    store = store_of(given)
    index = index_of(store)
    index[1] = index[1].model_copy(update={field: value})
    (store / INDEX).write_text(
        "".join(line.model_dump_json() + "\n" for line in index), encoding="utf-8"
    )

    place = f"{given.picks.folder.given}/{FOLDER}/{INDEX}"
    with pytest.raises(ValueError) as refusing:
        draft(given)

    assert str(refusing.value) == f"{place}: line 2: {kind}"
    assert value not in str(refusing.value)
    assert not out.exists()


def test_a_document_of_another_pillar_than_the_source_is_refused_as_changed_by_position(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A document whose slot names another pillar than the source's, its index line and its messages as the survey wrote them, is refused as changed since the survey by position and kind.

    The record of a coding source never carries a research run's facts.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    document = document_of(store, HAYSTACK_1)
    renamed_to_its_hash(
        store, document, with_slot(document, pillar="research", domain="ml")
    )

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="changed since the survey",
            raw_session_sha256=HAY_RUN_1,
            pick="haystack",
        )
    ]
    assert sorted(report.stacked) == sorted([UPSTREAM_1, UPSTREAM_2, HAYSTACK_2])
    assert "picks: pick 3 of 4: another pillar than the source's" in err
    assert "research" not in out.read_text(encoding="utf-8")


def test_a_document_whose_slot_names_another_source_is_passed_over_for_the_one_held_to_the_pick(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A correctly hashed document whose slot names another source, indexed first beside the survey's own: the door passes it over, said by position and kind, and writes the pick from the document naming the shortlist's source.

    Alone under the pick, such a document leaves the pick changed since the survey. Before, a
    document re-written under Run.source example-other was accepted whenever its messages,
    source id, pillar and model matched.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    document = document_of(store, HAYSTACK_1)
    other = with_slot(document, source="example-other")
    digest = hashlib.sha256(other.encode("utf-8")).hexdigest()
    (store / f"{digest}{SUFFIX}").write_text(other, encoding="utf-8")
    (line,) = [line for line in index_of(store) if line.source_id == HAYSTACK_1]
    index = (store / INDEX).read_text(encoding="utf-8")
    first = line.model_copy(update={"hash": digest}).model_dump_json() + "\n"
    (store / INDEX).write_text(first + index, encoding="utf-8")

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == []
    assert "picks: pick 3 of 4: another source than the pick's" in err
    assert "example-other" not in out.read_text(encoding="utf-8")
    assert "example-other" not in err

    alone_out = tmp_path / "alone.jsonl"
    (store / INDEX).write_text(first, encoding="utf-8")
    alone = draft(replace(given, out=GivenFile(str(alone_out), Resolved(alone_out))))
    assert [
        (r.source_id, r.reason) for r in alone.unfit if r.source_id == HAYSTACK_1
    ] == [(HAYSTACK_1, "changed since the survey")]


def test_a_run_under_two_documents_of_other_facts_is_bound_to_the_summarys_facts_or_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two documents under one run whose messages, model and pillar agree but whose task and language differ, the other row's listed first: the door passes the other row's over, said by position and kind, and writes the pick with its own summary's facts.

    Alone under the pick, the other row's document leaves the pick changed since the survey,
    never bound to it. Before, the first document under the key won and the pick's provenance
    was written over the other row's facts.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    document = document_of(store, HAYSTACK_1)
    other = with_slot(document, task="another-task", language="rust")
    digest = hashlib.sha256(other.encode("utf-8")).hexdigest()
    (store / f"{digest}{SUFFIX}").write_text(other, encoding="utf-8")
    (line,) = [line for line in index_of(store) if line.source_id == HAYSTACK_1]
    index = (store / INDEX).read_text(encoding="utf-8")
    first = line.model_copy(update={"hash": digest}).model_dump_json() + "\n"
    (store / INDEX).write_text(first + index, encoding="utf-8")

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == []
    assert [r.language for r in records_of(out) if r.source_id == HAYSTACK_1] == [
        "python"
    ]
    assert "picks: pick 3 of 4: another task than the summary's" in err
    assert "another-task" not in out.read_text(encoding="utf-8")
    assert "another-task" not in err

    alone_out = tmp_path / "alone.jsonl"
    (store / INDEX).write_text(first, encoding="utf-8")
    alone = draft(replace(given, out=GivenFile(str(alone_out), Resolved(alone_out))))
    assert [
        (r.source_id, r.reason, r.raw_session_sha256)
        for r in alone.unfit
        if r.source_id == HAYSTACK_1
    ] == [(HAYSTACK_1, "changed since the survey", HAY_RUN_1)]


def test_two_summaries_differing_in_language_give_the_pick_its_own_summarys_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two summary lines under one run id, task key, model and repository that differ in language alone, the other first, each with its document in the store: the pick, which names its language, is held to its own summary and document.

    The pick is written with its own language.

    Before, the first summary line under the four-field identity stood for the pick, and the
    other row's document bound to it.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    folder = given.picks.folder.path
    store = store_of(given)
    summaries_path = folder / SUMMARIES
    lines = summaries_path.read_text(encoding="utf-8").splitlines()
    summaries = [json.loads(line) for line in lines]
    (own,) = [s for s in summaries if s["source_id"] == HAYSTACK_1]
    other_summary = {**own, "language": "rust"}
    summaries_path.write_text(
        "".join(
            json.dumps(s, separators=(",", ":")) + "\n"
            for s in [other_summary, *summaries]
        ),
        encoding="utf-8",
    )
    document = document_of(store, HAYSTACK_1)
    other = with_slot(document, language="rust")
    digest = hashlib.sha256(other.encode("utf-8")).hexdigest()
    (store / f"{digest}{SUFFIX}").write_text(other, encoding="utf-8")
    (line,) = [line for line in index_of(store) if line.source_id == HAYSTACK_1]
    index = (store / INDEX).read_text(encoding="utf-8")
    first = line.model_copy(update={"hash": digest}).model_dump_json() + "\n"
    (store / INDEX).write_text(first + index, encoding="utf-8")

    report = draft(given)

    err = capsys.readouterr().err
    assert report.unfit == []
    assert [r.language for r in records_of(out) if r.source_id == HAYSTACK_1] == [
        "python"
    ]
    assert "picks: pick 3 of 4: another language than the summary's" in err


def test_two_summaries_of_other_facts_under_one_picks_identity_refuse_the_run_by_position(
    tmp_path: Path,
) -> None:
    """Two summary lines under one pick's whole identity that differ in a fact beyond it, the task's text: no door can tell which the pick is, so the run is refused at the read by the shortlist's place, the list and the position.

    Nothing is written.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    folder = given.picks.folder.path
    summaries_path = folder / SUMMARIES
    summaries = [
        json.loads(line)
        for line in summaries_path.read_text(encoding="utf-8").splitlines()
    ]
    (own,) = [s for s in summaries if s["source_id"] == HAYSTACK_1]
    other_summary = {**own, "task": "another-task"}
    summaries_path.write_text(
        "".join(
            json.dumps(s, separators=(",", ":")) + "\n"
            for s in [*summaries, other_summary]
        ),
        encoding="utf-8",
    )

    place = f"{given.picks.folder.given}/{SHORTLIST}"
    with pytest.raises(ValueError) as refusing:
        draft(given)

    assert str(refusing.value) == (
        f"{place}: haystack pick 1 of 2: {SUMMARIES} holds two runs of other facts "
        "under its identity"
    )
    assert "another-task" not in str(refusing.value)
    assert not out.exists()


def with_language(
    folder: Path, store: Path, source_id: str, raw_session_sha256: str, language: str
) -> None:
    """The survey's shortlist pick, summary line and document of the run with `language`, as a survey of a row in that language writes them, the document under its new hash and index line."""

    shortlist_path = folder / SHORTLIST
    shortlist = json.loads(shortlist_path.read_text(encoding="utf-8"))
    for candidates in (
        shortlist["trajectory_candidates"],
        shortlist["haystack_candidates"],
    ):
        for pick in candidates["picks"]:
            if pick["raw_session_sha256"] == raw_session_sha256:
                pick["language"] = language
    shortlist_path.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")
    summaries_path = folder / SUMMARIES
    summaries = []
    for line in summaries_path.read_text(encoding="utf-8").splitlines():
        summary = json.loads(line)
        if summary["source_id"] == source_id:
            summary["language"] = language
        summaries.append(json.dumps(summary, separators=(",", ":")))
    summaries_path.write_text(
        "".join(line + "\n" for line in summaries), encoding="utf-8"
    )
    document = document_of(store, source_id)
    renamed_to_its_hash(store, document, with_slot(document, language=language))


def test_a_resume_redoes_a_settled_line_whose_facts_are_not_the_picks_summarys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line written for the run's row in one language, resumed over a survey whose pick names the run in another: the line's facts are not the pick's summary's, so the resume drops it as a line of no current pick and writes the pick anew.

    The pick is never settled on the other row's line.

    Before, the provenance hash alone settled the pick, and the resume kept the other row's
    language.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    folder = given.picks.folder.path
    store = store_of(given)
    original = tmp_path / "original"
    shutil.copytree(folder, original)
    with_language(folder, store, HAYSTACK_1, HAY_RUN_1, "rust")

    first = draft(given)
    assert first.unfit == []
    assert [r.language for r in records_of(out) if r.source_id == HAYSTACK_1] == [
        "rust"
    ]

    shutil.rmtree(folder)
    shutil.copytree(original, folder)
    again = draft(given)

    err = capsys.readouterr().err
    assert again.unfit == []
    assert again.picks is not None
    assert again.picks.redone == 1
    assert [r.language for r in records_of(out) if r.source_id == HAYSTACK_1] == [
        "python"
    ]
    assert "picks: 1 line(s) of no current pick, dropped" in err


def test_the_scan_holds_a_row_to_the_picks_task_kind_language_and_domain(
    tmp_path: Path,
) -> None:
    """Under the scan, a pick whose summary names another language than the row's is not that row: the pick is changed since the survey, never written over the row's facts."""

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS)
    assert given.picks is not None
    folder = given.picks.folder.path
    shortlist_path = folder / SHORTLIST
    shortlist = json.loads(shortlist_path.read_text(encoding="utf-8"))
    for pick in shortlist["haystack_candidates"]["picks"]:
        if pick["raw_session_sha256"] == HAY_RUN_1:
            pick["language"] = "rust"
    shortlist_path.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")
    summaries_path = folder / SUMMARIES
    summaries = []
    for line in summaries_path.read_text(encoding="utf-8").splitlines():
        summary = json.loads(line)
        if summary["source_id"] == HAYSTACK_1:
            summary["language"] = "rust"
        summaries.append(json.dumps(summary, separators=(",", ":")))
    summaries_path.write_text(
        "".join(line + "\n" for line in summaries), encoding="utf-8"
    )

    report = draft(given)

    assert [(r.source_id, r.reason) for r in report.unfit] == [
        (HAYSTACK_1, "changed since the survey")
    ]
    assert HAYSTACK_1 not in [r.source_id for r in records_of(out)]


def test_the_store_door_hands_its_lines_on_as_notices_and_writes_nothing_to_stderr_itself(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The store door, iterated on its own with a document gone from the store, says nothing on stderr itself: the line is handed on as a Notice for the consumer to say, as the scan door hands its lines on.

    Before, stored_run and held_to_pick wrote to stderr directly, so a consumer on another
    thread, or one holding the lines, never saw them.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    store = store_of(given)
    document_of(store, HAYSTACK_2).unlink()
    picks = read_picks(given.picks)
    capsys.readouterr()

    handed = list(
        pick_sessions(picks, RETRY, (), counter_of("words", 1), settled=set())
    )

    err = capsys.readouterr().err
    assert err == ""
    notices = [h.said for h in handed if isinstance(h, Notice)]
    assert notices == ["picks: pick 4 of 4: No such file or directory"]
    assert [
        (h.source_id, h.reason) for h in handed if isinstance(h, RefusedSession)
    ] == [(HAYSTACK_2, "changed since the survey")]
    assert sum(1 for h in handed if isinstance(h, Session)) == 3


def test_two_picks_sharing_a_provenance_record_are_refused_at_the_read_by_position(
    tmp_path: Path,
) -> None:
    """A hand-edited shortlist with two picks of one list sharing every field of the provenance record and differing in language alone: the two would settle under one identity, so the run is refused at the read by place, list and position.

    The survey's picker places a run once per list, so only a hand-edited shortlist reaches it.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS)
    assert given.picks is not None
    folder = given.picks.folder.path
    shortlist_path = folder / SHORTLIST
    shortlist = json.loads(shortlist_path.read_text(encoding="utf-8"))
    haystack = shortlist["haystack_candidates"]["picks"]
    (own,) = [pick for pick in haystack if pick["raw_session_sha256"] == HAY_RUN_1]
    haystack.append({**own, "language": "rust"})
    shortlist_path.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")
    summaries_path = folder / SUMMARIES
    summaries = [
        json.loads(line)
        for line in summaries_path.read_text(encoding="utf-8").splitlines()
    ]
    (summary,) = [s for s in summaries if s["source_id"] == HAYSTACK_1]
    summaries_path.write_text(
        "".join(
            json.dumps(s, separators=(",", ":")) + "\n"
            for s in [*summaries, {**summary, "language": "rust"}]
        ),
        encoding="utf-8",
    )

    place = f"{given.picks.folder.given}/{SHORTLIST}"
    with pytest.raises(ValueError) as refusing:
        draft(given)

    assert str(refusing.value) == (
        f"{place}: haystack pick 3 of 3: another pick shares its provenance record"
    )
    assert not out.exists()


def test_a_store_holding_a_strict_subset_of_the_picks_yields_a_problem_per_absent_pick_and_adds_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A store whose index lists one of the four picks: the three others are problems, not found at the revision, the one line and the three problems add up to the picks on each side, and the run ends without the end-of-run refusal.

    The data thread's first run over a store holding 64 of 245 picks wrote 64 lines and said
    nothing of the rest, under the census that kept one refusal per source id.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    store = store_of(given)
    kept = [line for line in index_of(store) if line.source_id == UPSTREAM_2]
    (store / INDEX).write_text(
        "".join(line.model_dump_json() + "\n" for line in kept), encoding="utf-8"
    )

    report = draft(given)

    err = capsys.readouterr().err
    assert report.stacked == [UPSTREAM_2]
    assert [(r.source_id, r.reason, r.pick) for r in report.unfit] == [
        (UPSTREAM_1, "not found at the revision", "trajectory"),
        (HAYSTACK_1, "not found at the revision", "haystack"),
        (HAYSTACK_2, "not found at the revision", "haystack"),
    ]
    assert picked_lines(err)[-1] == (
        "picks: trajectories: 1 line(s), 1 problem(s), 2 pick(s), cap 500; "
        "haystack: 0 line(s), 2 problem(s), 2 pick(s), cap 200"
    )
    assert "do not add up" not in err


def second_haystack_under_the_first_id(folder: Path) -> None:
    """The staged summaries and shortlist with HAYSTACK_2's row and its pick under HAYSTACK_1's source id: two distinct runs of one dataset row, the pick still naming its own summary line, which the identity finds by the source id too."""

    summaries_path = folder / SUMMARIES
    summaries = [
        json.loads(line)
        for line in summaries_path.read_text(encoding="utf-8").splitlines()
    ]
    for summary in summaries:
        if summary["source_id"] == HAYSTACK_2:
            summary["source_id"] = HAYSTACK_1
    summaries_path.write_text(
        "".join(json.dumps(s, separators=(",", ":")) + "\n" for s in summaries),
        encoding="utf-8",
    )
    shortlist_path = folder / SHORTLIST
    shortlist = json.loads(shortlist_path.read_text(encoding="utf-8"))
    for pick in shortlist["haystack_candidates"]["picks"]:
        if pick["source_id"] == HAYSTACK_2:
            pick["source_id"] = HAYSTACK_1
    shortlist_path.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")


def test_two_distinct_runs_under_one_source_id_both_in_the_store_each_yield_a_line_or_a_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two picks of two distinct runs under one source id, both documents in the store: the first stands as a line, the second is a problem naming the pick, as root build keys a source's records by source id.

    The counts add up and the run ends without the end-of-run refusal. Before the census said
    so, the second session was dropped behind the first's source id with no problem said, and
    the run died on the count line.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    folder = given.picks.folder.path
    store = store_of(given)
    second_haystack_under_the_first_id(folder)
    document = document_of(store, HAYSTACK_2)
    renamed_to_its_hash(store, document, with_slot(document, source_id=HAYSTACK_1))
    index = [
        line.model_copy(update={"source_id": HAYSTACK_1})
        if line.source_id == HAYSTACK_2
        else line
        for line in index_of(store)
    ]
    (store / INDEX).write_text(
        "".join(line.model_dump_json() + "\n" for line in index), encoding="utf-8"
    )

    report = draft(given)

    err = capsys.readouterr().err
    assert sorted(report.stacked) == sorted([UPSTREAM_1, UPSTREAM_2, HAYSTACK_1])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="another pick stands under the same source id in its source",
            raw_session_sha256=HAY_RUN_2,
            pick="haystack",
        )
    ]
    assert report.picks is not None
    assert (report.picks.trajectories, report.picks.haystack) == (
        PickTally(picks=2, lines=2, problems=0),
        PickTally(picks=2, lines=1, problems=1),
    )
    assert "do not add up" not in err


def test_a_pick_absent_from_the_store_beside_a_standing_run_of_the_same_source_id_is_a_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two picks under one source id, two runs of one dataset row: the one the store holds is written, the one it lacks is a problem beside it, never dropped as a copy of the standing one.

    The counts add up on each side.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )
    assert given.picks is not None
    folder = given.picks.folder.path
    store = store_of(given)
    second_haystack_under_the_first_id(folder)
    index = [line for line in index_of(store) if line.source_id != HAYSTACK_2]
    (store / INDEX).write_text(
        "".join(line.model_dump_json() + "\n" for line in index), encoding="utf-8"
    )

    report = draft(given)

    err = capsys.readouterr().err
    assert sorted(report.stacked) == sorted([UPSTREAM_1, UPSTREAM_2, HAYSTACK_1])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(HAYSTACK_1),
            reason="not found at the revision",
            raw_session_sha256=HAY_RUN_2,
            pick="haystack",
        )
    ]
    assert picked_lines(err)[-1] == (
        "picks: trajectories: 2 line(s), 0 problem(s), 2 pick(s), cap 500; "
        "haystack: 1 line(s), 1 problem(s), 2 pick(s), cap 200"
    )


def test_picks_atif_names_a_store_outside_the_picks_folder_and_needs_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--picks-atif DIR hands the door a store that lies outside the picks folder, as given; the run takes it over a folder without its own, and the flag on a logs line is a usage error naming --picks."""

    folder, staged = surveyed(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    store = stored(elsewhere)
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED_REPORT)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    line = [
        "root",
        "draft",
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
    ]
    picks = [
        "--picks",
        str(folder),
        "--license",
        str(license_file),
        "--sessions-only",
        "--picks-atif",
        str(store),
    ]

    args = build_parser().parse_args([*line, *picks, "--dry-run"])
    args.run(args)
    (given,) = taken
    assert given.picks is not None
    assert given.picks.atif == GivenFolder(Given(str(store)), store)
    read = read_picks(replace(given.picks, sources={staged.name: staged}))
    assert read.store is not None
    assert (read.store.folder, read.store.identity) == (store, index_hash(store))

    logs = [*line, str(LOGS), "--log-format", "claude-code", "--picks-atif", str(store)]
    with pytest.raises(SystemExit) as calling:
        args = build_parser().parse_args(logs)
        args.run(args)
    assert calling.value.code == 2


def test_the_count_line_and_the_plan_hold_under_the_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run's own lines under the store: the plan line as the scan says it, the store's line after it, and the count line adding up, so the data thread's log reads the same either way."""

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, store=True
    )

    draft(given)

    err = capsys.readouterr().err
    assert picked_lines(err) == [
        (
            "plan: source an unregistered source, revision files on disk, 2 trajectory pick(s) "
            "to write without a trajectory, 2 haystack pick(s) to write, 0 pick(s) refused at the door"
        ),
        (
            "picks: trajectories: 2 line(s), 0 problem(s), 2 pick(s), cap 500; "
            "haystack: 2 line(s), 0 problem(s), 2 pick(s), cap 200"
        ),
    ]
    lines = err.splitlines()
    assert lines.index(STORE_LINE) == lines.index(picked_lines(err)[0]) + 1
    assert str(store_of(given)) not in err

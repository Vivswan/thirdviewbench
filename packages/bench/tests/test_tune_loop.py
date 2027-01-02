"""The loop's identity.

An id that is the record's own sha256 so any changed field is refused, a root stored absolute that
must be the record's own folder with every path the canonical one under it, the locked seed and
resamples at read, the four splits checked disjoint by session with the sealed set read for its
sessions alone, the templates pinned from Tune-side paths and refused when they are no templates
or name an unknown placeholder, and every pinned file, the Round-0 runs among them, verified before
a later command reads an input.
"""

import json
import shutil
from pathlib import Path

import pytest
from helpers.tune import (
    candidate_file,
    given,
    loop_stub,
    pinned,
    placed,
    round0_stub,
    truths_of,
)

from thirdviewbench.contracts.refusal import Place, file_place
from thirdviewbench.contracts.tune.loop import Loop, Round0
from thirdviewbench.data.tune.constants import FIND, RESAMPLES, SEED, Template
from thirdviewbench.data.tune.loop import (
    pins_of,
    read_loop,
    require_disjoint,
    require_distinct,
    require_fresh,
    require_template,
    same_loop,
    sealed_identity,
    sessions_of,
    sessions_sha256,
    verify,
    with_identity,
)
from thirdviewbench.data.tune.round.brief import SHIPPED_TEMPLATES
from thirdviewbench.data.tune.util import identity_of, sha256_of, write_record


def locked_loop(tmp_path: Path) -> Loop:
    """A loop under tmp_path with the locked seed and resamples and a Round 0 file to pin, as read_loop requires."""

    round0_path = tmp_path / "round0.json"
    round0_path.write_text("{}\n", encoding="utf-8")

    return with_identity(
        loop_stub(
            truths_of(8), folder=tmp_path, resamples=RESAMPLES, seed=SEED
        ).model_copy(update={"round0": pinned(round0_path)})
    )


def test_the_loop_id_is_the_records_own_sha256_and_any_changed_field_is_refused(
    tmp_path: Path,
) -> None:
    """Codex's copy with B changed to 1 under the original id: the id is recomputed from the record and refused; so is a changed seed or reading run; a re-signed record with another B or seed is refused at read against the locked constants."""

    loop = locked_loop(tmp_path)
    path = tmp_path / "loop.json"
    write_record(path, loop)

    assert loop.id == identity_of(loop)
    assert read_loop(given(path)).id == loop.id
    for field, value in (
        ("resamples", 1),
        ("seed", 2),
        ("reading_runs", {FIND: 2}),
    ):
        write_record(path, loop.model_copy(update={field: value}))
        with pytest.raises(
            ValueError,
            match=r"the loop record's id is not its own sha256 .*: the record has changed",
        ):
            read_loop(given(path))

    write_record(path, with_identity(loop.model_copy(update={"resamples": 1})))
    with pytest.raises(
        ValueError,
        match="runs 1 resamples under the seed 20261227, not the locked 2000",
    ):
        read_loop(given(path))


def test_the_loops_root_is_absolute_its_own_folder_and_every_path_the_canonical_one(
    tmp_path: Path,
) -> None:
    """Codex's copy into another folder: a loop file whose own folder is not the recorded root is refused, so a copy never reopens the loop.

    A relative root, or a log, lock, replay or Round 0 path other than the canonical one under the
    root, is refused by the record itself.
    """

    loop = locked_loop(tmp_path)
    elsewhere = tmp_path / "copy"
    elsewhere.mkdir()
    write_record(elsewhere / "loop.json", loop)
    with pytest.raises(
        ValueError, match=r"loop.json: the loop names a root that is not its own folder"
    ):
        read_loop(given(elsewhere / "loop.json"))

    with pytest.raises(ValueError, match="is not an absolute resolved path"):
        loop.model_copy(
            update={"root": "loop-root", "rounds_path": "loop-root/rounds.jsonl"}
        ).model_validate(loop.model_copy(update={"root": "loop-root"}).model_dump())

    for field, value in (
        ("rounds_path", str(tmp_path / "rounds2.jsonl")),
        ("lock_path", "/elsewhere/lock.json"),
        ("replay_path", str(tmp_path / "later" / "replay.json")),
    ):
        with pytest.raises(
            ValueError, match="is not the canonical path under the root"
        ):
            Loop.model_validate(loop.model_copy(update={field: value}).model_dump())


def test_the_sealed_units_file_is_read_for_its_sessions_alone(tmp_path: Path) -> None:
    """Round 0 keeps the sealed file's sha256 and session set, no label, no count of positives, no measured leaf; a line without a session id is refused by line."""

    path = tmp_path / "sealed.jsonl"
    path.write_text(
        '{"session": "b", "uuid": "1", "label": "positive", "leaves": ["too_long"], "choices": {}}\n'
        '{"session": "a", "uuid": "2", "label": "negative", "leaves": [], "choices": {}}\n'
        '{"session": "b", "uuid": "3", "label": "positive", "leaves": ["too_long"], "choices": {}}\n',
        encoding="utf-8",
    )

    sessions = sessions_of(given(path))
    identity = sealed_identity(given(path), sessions)

    assert sessions == ["b", "a", "b"]
    assert identity.sessions == 2
    assert identity.sessions_sha256 == sessions_sha256(["a", "b"])
    assert identity.units_sha256 == sha256_of(path)
    assert set(identity.model_dump()) == {
        "units",
        "units_sha256",
        "sessions",
        "sessions_sha256",
    }
    path.write_text('{"uuid": "1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"sealed.jsonl:1: no session id"):
        sessions_of(given(path))


def test_two_splits_declared_on_one_units_file_are_refused_by_the_bytes(
    tmp_path: Path,
) -> None:
    """Codex's Val Runs record pointing at the sealed units file: two split names hashing to one file are refused before a line of it is read."""

    one = tmp_path / "one.jsonl"
    one.write_text('{"session": "a", "uuid": "1"}\n', encoding="utf-8")
    other = tmp_path / "other.jsonl"
    other.write_text('{"session": "b", "uuid": "1"}\n', encoding="utf-8")
    same = tmp_path / "same.jsonl"
    same.write_bytes(one.read_bytes())

    require_distinct({"random": given(one), "keyword": given(other)})
    with pytest.raises(ValueError, match=r"^two splits share a units file$"):
        require_distinct(
            {"random": given(other), "val": given(one), "sealed": given(same)}
        )


def test_round_zero_carries_the_find_call_and_the_section() -> None:
    """The Round 0 record refuses a views table without the find call and a tune, val or sections table without the section."""

    whole = round0_stub().model_dump()

    for table in ("tune", "val", "sections", "views"):
        with pytest.raises(ValueError, match="names other sections than find"):
            Round0.model_validate({**whole, table: {}})


def test_splits_that_share_a_session_are_refused_by_name_and_count() -> None:
    """Tune, Val and Sealed are whole sessions apart; the same units file given twice shares every session."""

    require_disjoint(
        {"random": ["a", "b"], "keyword": ["c"], "val": ["d", "e"], "sealed": ["f"]}
    )

    with pytest.raises(
        ValueError, match=r"the random and sealed splits share 2 session\(s\)"
    ):
        require_disjoint(
            {
                "random": ["a", "b", "x"],
                "keyword": ["c"],
                "val": ["d"],
                "sealed": ["a", "b"],
            }
        )


def test_a_root_that_holds_a_loop_or_a_round_zero_is_refused(tmp_path: Path) -> None:
    """A second Round 0 under the same root is refused by the presence of the first: one loop per root."""

    require_fresh(tmp_path)
    (tmp_path / "loop.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"loop.json: the loop is already there"):
        require_fresh(tmp_path)


def test_a_template_must_be_a_template_with_known_placeholders_from_a_tune_side_path(
    tmp_path: Path,
) -> None:
    """Codex's cases: a neutrally named units file offered as a template is refused for opening like JSON, a text naming no field as no template, a text naming an unknown placeholder before any bundle is made.

    A template under a val folder is refused by path; a missing one by name.
    """

    folder = tmp_path / "templates"
    folder.mkdir()
    paths: dict[Template, Path] = {}
    for name in ("proposer", "trimmer", "merger"):
        paths[name] = folder / f"{name}.md"
        shutil.copyfile(SHIPPED_TEMPLATES / f"{name}.md", paths[name])

    pins = pins_of(placed(paths), "2026-01-01T00:00:00+00:00")
    assert set(pins.templates) == {"proposer", "trimmer", "merger"}

    units = tmp_path / "neutral.jsonl"
    units.write_text(
        json.dumps(
            {"session": "x", "uuid": "1", "label": "positive", "leaves": ["too_long"]}
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="opens like JSON, which a template never does"
    ):
        require_template(given(units))
    with pytest.raises(ValueError, match="opens like JSON"):
        pins_of(placed({**paths, "proposer": units}), "2026-01-01T00:00:00+00:00")

    plain = tmp_path / "plain.md"
    plain.write_text("# A brief with nothing to fill\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"names none of the generator's fields \(\$round, "
    ):
        pins_of(placed({**paths, "trimmer": plain}), "2026-01-01T00:00:00+00:00")

    typo = tmp_path / "typo.md"
    typo.write_text("# Round $round\n\n$typo\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"typo.md:3: names a field the generator does not fill"
    ):
        pins_of(placed({**paths, "merger": typo}), "2026-01-01T00:00:00+00:00")

    malformed = tmp_path / "malformed.md"
    malformed.write_text("# Round $round\n\ncosts $5\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"malformed.md:3: a dollar sign opens no field name at column 7",
    ):
        pins_of(placed({**paths, "merger": malformed}), "2026-01-01T00:00:00+00:00")
    malformed.write_text("# Round $round $$\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"malformed.md:1: a dollar sign opens no field"
    ):
        require_template(given(malformed))
    malformed.write_text("# Round ${round} and ${section\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"malformed.md:1: a dollar sign opens no field"
    ):
        require_template(given(malformed))

    held = tmp_path / "val" / "proposer.md"
    held.parent.mkdir()
    shutil.copyfile(SHIPPED_TEMPLATES / "proposer.md", held)
    with pytest.raises(
        ValueError,
        match="sits under a Val or Sealed folder, which never reaches a proposer",
    ):
        pins_of(placed({**paths, "proposer": held}), "2026-01-01T00:00:00+00:00")

    with pytest.raises(ValueError, match="no such template"):
        pins_of(
            placed({**paths, "merger": tmp_path / "none.md"}),
            "2026-01-01T00:00:00+00:00",
        )


def test_a_loop_whose_pinned_files_moved_is_refused_before_anything_is_read(
    tmp_path: Path,
) -> None:
    """Round 0, the locks record, the baseline file, each template, each frozen units file and each Round-0 run file are re-hashed; a moved one is named with what it is."""

    folder = tmp_path / "templates"
    folder.mkdir()
    paths: dict[Template, Path] = {}
    for name in ("proposer", "trimmer", "merger"):
        paths[name] = folder / f"{name}.md"
        shutil.copyfile(SHIPPED_TEMPLATES / f"{name}.md", paths[name])
    loop = with_identity(
        locked_loop(tmp_path).model_copy(
            update={"pins": pins_of(placed(paths), "2026-01-01T00:00:00+00:00")}
        )
    )
    write_record(tmp_path / "loop.json", loop)

    verify(loop, file_place("loop.json"))
    assert read_loop(given(tmp_path / "loop.json")).id == loop.id

    paths["trimmer"].write_text("changed $round\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the trimmer template has moved"):
        verify(loop, file_place("loop.json"))

    shutil.copyfile(SHIPPED_TEMPLATES / "trimmer.md", paths["trimmer"])
    Path(loop.baseline.path).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the baseline question set has moved"):
        read_loop(given(tmp_path / "loop.json"))

    candidate_file("baseline", folder=tmp_path)
    Path(loop.runs["random"][FIND][0].records.path).write_text(
        "changed\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="a Round-0 random find run file has moved"):
        read_loop(given(tmp_path / "loop.json"))

    Path(loop.runs["random"][FIND][0].records.path).write_text(
        "random find records\n", encoding="utf-8"
    )
    Path(loop.sealed.units).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the sealed units file has moved"):
        read_loop(given(tmp_path / "loop.json"))

    Path(loop.sealed.units).write_text("sealed\n", encoding="utf-8")
    Path(loop.locks.path).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the locks record has moved"):
        read_loop(given(tmp_path / "loop.json"))


def test_the_session_set_hash_and_the_loop_check_bind_records_to_one_loop() -> None:
    """The session set hashes the same whatever the units' order; a record of another loop is refused by place."""

    loop = loop_stub(truths_of(8))

    assert sessions_sha256(["b", "a", "a"]) == sessions_sha256(["a", "b"])
    assert sessions_sha256(["a"]) != sessions_sha256(["b"])
    assert candidate_file("x").sha256 != loop.baseline.sha256
    same_loop(loop, loop.id, Place("x.json"))
    with pytest.raises(
        ValueError, match=r"x.json: belongs to the loop ffffffffffff, not"
    ):
        same_loop(loop, "ff" * 32, Place("x.json"))

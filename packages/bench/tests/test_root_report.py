"""thirdviewbench root check --report over hand-written store tiers: the report the selection reads, the sessions the near-duplicate pairs drop with the pair that dropped each, the root's phase and the cosine the pairs were checked above."""

from pathlib import Path

import pytest
from helpers.root import (
    AXES,
    CHAT,
    EMBEDDER,
    NEAR_FIRST,
    NEAR_WORDS,
    REWORDED,
    SIMILAR,
    SOURCE,
    SUBAGENT,
    TASK,
    embedding,
    public_axes,
    run,
    two_tiers,
    with_embeddings,
)

from thirdviewbench.contracts.build import CheckReport

# The public tier's agentic source and its chat source, as a pair line labels a session.
AGENT = SOURCE.name
CHAT_NAME = CHAT.name


def report_at(path: Path) -> CheckReport:
    """The check report written at the path."""

    return CheckReport.model_validate_json(path.read_bytes())


def test_the_report_names_each_dropped_session_with_the_pair_that_dropped_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the drop rule and the report's fields.

    Within the tier the later of a pair by row order is dropped and the earlier kept; across tiers
    the public tier's session is kept whichever root the check ran over; each dropped session is
    listed once with the pair, the report says the root, its phase and the cosine, and it is
    written before the problems are read.
    """

    public, private = two_tiers(tmp_path)
    public_axes(public, near_within=True)
    with_embeddings([embedding(AGENT, REWORDED.session_sha256, NEAR_FIRST)])(private)
    public_report = tmp_path / "public.json"
    private_report = tmp_path / "private.json"

    code, _, err = run(
        [str(public), "--near-duplicate", "0.9", "--report", str(public_report)],
        capsys,
    )

    assert (code, err) == (
        1,
        [
            f"embeddings: {SOURCE}/embeddings.parquet row 2 and {SOURCE}/embeddings.parquet row 3 are near duplicates under model 1 of 1: {NEAR_WORDS}",
            f"embeddings: {SOURCE}/embeddings.parquet row 1 and private:{SOURCE}/embeddings.parquet row 1 are near duplicates under model 1 of 1: {NEAR_WORDS}",
            f"2 problem(s) under {public}",
        ],
    )
    report = report_at(public_report)
    assert (report.root, report.phase, report.near_duplicate) == (
        str(public),
        "sessions",
        0.9,
    )
    assert [
        (entry.session, entry.kept, entry.model, round(entry.cosine, 4))
        for entry in report.dropped
    ] == [
        (
            f"{AGENT}/{SIMILAR.session_sha256}",
            f"{AGENT}/{SUBAGENT.session_sha256}",
            EMBEDDER,
            0.9572,
        ),
        (
            f"private:{AGENT}/{REWORDED.session_sha256}",
            f"{AGENT}/{TASK.session_sha256}",
            EMBEDDER,
            0.9572,
        ),
    ]

    code, _, err = run(
        [str(private), "--near-duplicate", "0.9", "--report", str(private_report)],
        capsys,
    )

    assert (code, err) == (
        1,
        [
            f"embeddings: {SOURCE}/embeddings.parquet row 1 and public:{SOURCE}/embeddings.parquet row 1 are near duplicates under model 1 of 1: {NEAR_WORDS}",
            f"1 problem(s) under {private}",
        ],
    )
    assert [
        (entry.session, entry.kept) for entry in report_at(private_report).dropped
    ] == [
        (f"{AGENT}/{REWORDED.session_sha256}", f"public:{AGENT}/{TASK.session_sha256}")
    ]


def test_a_clean_root_writes_an_empty_report_with_its_phase_and_a_report_under_the_tier_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A root with its trajectory and no near pair writes a report in the trajectories phase with no dropped session and no cosine when none was given.

    A report placed under the tier, where the layout check would find it, is a usage error before
    any file is read, as root build's --report is.
    """

    public, _ = two_tiers(tmp_path, trajectories=True)
    report_path = tmp_path / "check.json"

    code, _, err = run([str(public), "--report", str(report_path)], capsys)

    assert (code, err) == (0, [])
    assert report_at(report_path).model_dump() == {
        "root": str(public),
        "tier": public.name,
        "phase": "trajectories",
        "near_duplicate": None,
        "pairs_checked": False,
        "dropped": [],
    }

    code, out, err = run([str(public), "--report", str(public / "report.json")], capsys)

    assert (code, out) == (2, [])
    assert err[-1].endswith(
        f"--report: {public / 'report.json'} sits under the tier {public}"
    )


def test_a_report_path_at_a_file_that_is_no_report_of_the_command_is_refused_and_an_earlier_report_is_written_over(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report guard reads a file already at --report before any write: a sibling tier's embeddings file, or any file that is not an earlier report of this command, is refused untouched at exit 2; a rerun over its own earlier report writes it again."""

    public, private = two_tiers(tmp_path)
    with_embeddings([embedding(AGENT, REWORDED.session_sha256, AXES[0])])(private)
    taken = private / SOURCE / "embeddings.parquet"
    before = taken.read_bytes()

    code, out, err = run([str(public), "--report", str(taken)], capsys)

    assert (code, out) == (2, [])
    assert err[-1].endswith(
        f"--report: {taken} is a file that is no report of this command"
    )
    assert taken.read_bytes() == before

    report_path = tmp_path / "check.json"
    first = run([str(public), "--report", str(report_path)], capsys)
    written = report_path.read_bytes()
    again = run([str(public), "--report", str(report_path)], capsys)

    assert first[0] == again[0]
    assert report_path.read_bytes() == written
    assert report_at(report_path).phase == "sessions"


def test_a_checked_root_with_a_source_named_outside_the_rule_is_compared_with_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a source folder of the checked root named outside the rule reached the report's label through its own rows.

    The pair and overlap checks skip such a root and say so, the layout names the folder as it
    always has and the rows under it as another source's than their folder, and the report drops
    nothing.
    """

    public, _ = two_tiers(tmp_path)
    public_axes(public, near_within=True)
    (public / CHAT).rename(public / "sources" / "CHAT-UPPER")
    report_path = tmp_path / "check.json"

    code, out, err = run(
        [str(public), "--near-duplicate", "0.9", "--report", str(report_path)],
        capsys,
    )

    assert (code, err) == (
        1,
        [
            "layout: sources/CHAT-UPPER: a source name matches [a-z0-9][a-z0-9._-]{0,63}",
            "layout: sources/CHAT-UPPER/sessions.parquet: row 1: names another source than its folder",
            "layout: sources/CHAT-UPPER/embeddings.parquet: row 1: names another source than its folder",
            f"3 problem(s) under {public}",
        ],
    )
    assert out[6:8] == [
        "overlap: skipped, a source name matches [a-z0-9][a-z0-9._-]{0,63} under sources/, which the layout names",
        "embeddings: skipped, a source name matches [a-z0-9][a-z0-9._-]{0,63} under sources/, which the layout names",
    ]
    assert report_at(report_path).dropped == []
    assert "CHAT-UPPER" not in report_path.read_text(encoding="utf-8")

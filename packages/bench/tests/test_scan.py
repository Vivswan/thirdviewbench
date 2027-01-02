"""The keyword scan over the hand-written logs under tests/data/scan: the three files and a rerun's bytes, the labelled rerun, the figures, the word lists, the relay rules, and the refusals by place and kind.

The expected files are the fidelity control: at promotion their hit rows, pairs rows and stage
counts were checked equal to the study's own scan and selection scripts over these logs.
"""

import errno
import json
import os
import re
import shutil
from pathlib import Path

import pytest

import thirdviewbench.data.scan.hits as hits_module
import thirdviewbench.data.scan.run as run_module
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import FormReason
from thirdviewbench.contracts.scan import Relay, ScanReport, Usage
from thirdviewbench.data.scan.pairs import LABEL_COMMENT, LABEL_HEADER, read_labels
from thirdviewbench.data.scan.shape import ProseSplit, prose_split
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "scan"
EXPECTED = DATA / "expected"
WORDS = DATA / "words"
LABELS = DATA / "labels.tsv"
ROOTS = ["--root", f"alpha={DATA / 'alpha'}", "--root", f"beta={DATA / 'beta'}"]
FORMAT = ["--log-format", "claude-code"]
BAD = ["--root", f"bad={DATA / 'bad'}"]

# The four logs under the bad root: one no JSON at its second line, one whose user line carries no uuid, one whose two user lines carry a uuid that is none and a timestamp with no zone, one of five lines each outside the strict boundary in one way.
BROKEN = "eeeeeeee-5555-4555-8555-555555555555.jsonl"
UNIDENTIFIED = "ffffffff-6666-4666-8666-666666666666.jsonl"
MALFORMED = "gggggggg-7777-4777-8777-777777777777.jsonl"
LOOSE = "jjjjjjjj-aaaa-4aaa-8aaa-aaaaaaaaaaaa.jsonl"

# The sentence planted in one reader turn of alpha's first log: the hit list's prefix may carry it, nothing else may.
PLANTED = "the passphrase is hunter-orange-42"

# The uuid prefixes of the turn carrying the continued-session tag and of the subagent log's turn, which the relay rules drop.
TAGGED = "0b020005"
SUBAGENT = "0d0d0001"

# The three files, in the order written, which is their sorted order too.
FILES = ("hits.tsv", "pairs.tsv", "report.json")

# The one line of counts a run over the two roots ends with.
SUMMARY = "scan: 5 logs, 21 reader turns, 13 hits, 13 phrase rows, 7 pairs, 0 logs refused, 0 lines refused"

# A labels header and a row the contract takes, which each refusal case below changes in one place.
HEADER = "set\tn\troot\tsession8\tturn_uuid8\tturn_idx\tnote\tpushback\tobject\n"
LABEL = "primary\t1\talpha\taaaaaaaa\t0a010003\t2\t-\tyes\treply\n"

# The header and the row of a labels file carrying a reader's own columns, all invented here: five after the nine, the never-read column and the pushback column under other names, and the values that fill the five.
OWN_HEADER = HEADER.rstrip("\n") + "\techo\techo_object\tconcur\tclosed_on\taside\n"
RENAMED_HEADER = OWN_HEADER.replace("\tnote\tpushback\t", "\tmargin\tpushed_back\t")
OWN_TAIL = "\tno\theading\t\t2026-04-05\tan example aside"
OWN_LABEL = LABEL.rstrip("\n") + OWN_TAIL + "\n"

# A table of three rows of two 13-word cells glued to their pipes: 78 prose words over 77 whitespace words, the pack's ratio past one.
WIDE_ROW = "|a b c d e f g h i j k l m|n o p q r s t u v w x y z|"
WIDE_CELLS = f"|h|k|\n|-|-|\n{WIDE_ROW}\n{WIDE_ROW}\n{WIDE_ROW}"


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """The command run with `argv` after `audit scan --log-format claude-code`, its stderr handed back."""

    args = build_parser().parse_args(["audit", "scan", *FORMAT, *argv])
    args.run(args)

    return capsys.readouterr().err


def written(out: Path) -> dict[str, bytes]:
    """Every file under `out` by name, in sorted order, with its bytes."""

    return {path.name: path.read_bytes() for path in sorted(out.iterdir())}


def report_of(out: Path) -> ScanReport:
    """The report a run wrote under `out`."""

    return ScanReport.model_validate_json((out / "report.json").read_bytes())


def refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """A command line refused at exit 2, its stderr handed back."""

    with pytest.raises(SystemExit) as refusal:
        run(argv, capsys)

    assert refusal.value.code == 2

    return capsys.readouterr().err


def ended(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """A run that ended on one line of its own after the parse, that line handed back."""

    with pytest.raises(SystemExit) as end:
        run(argv, capsys)

    assert isinstance(end.value.code, str)

    return end.value.code


def a_root(tmp_path: Path, name: str, lines: list[dict[str, object]]) -> Path:
    """A root under tmp_path holding one compact log of `lines` under one project, its path handed back."""

    project = tmp_path / name / "proj"
    project.mkdir(parents=True)
    log = project / "abababab-1111-4111-8111-111111111111.jsonl"
    log.write_text(
        "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines),
        encoding="utf-8",
    )

    return tmp_path / name


def words_folder(tmp_path: Path, **lists: str | bytes | None) -> Path:
    """A words folder under tmp_path: the three files as DATA's words folder has them, each overridden by `lists` under its stem with an underscore for the dash, left out under None."""

    folder = tmp_path / "words"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("keywords.txt", "phrases.txt", "next-turn.txt"):
        stem = name.removesuffix(".txt").replace("-", "_")
        content = lists.get(stem, (WORDS / name).read_text(encoding="utf-8"))
        if content is None:
            continue
        if isinstance(content, bytes):
            (folder / name).write_bytes(content)
        else:
            (folder / name).write_text(content, encoding="utf-8")

    return folder


def a_turn(index: int, moment: str, text: str) -> dict[str, object]:
    """A user line of a hand-written log."""

    return {
        "type": "user",
        "uuid": f"0c0c{index:04x}-0000-4000-8000-000000000000",
        "timestamp": moment,
        "message": {"role": "user", "content": text},
    }


def a_reply(index: int, moment: str, text: str, tokens: int) -> dict[str, object]:
    """An assistant line of a hand-written log with its usage."""

    return {
        "type": "assistant",
        "uuid": f"0c0c{index:04x}-0000-4000-8000-000000000000",
        "timestamp": moment,
        "message": {
            "role": "assistant",
            "model": "example-model",
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": tokens, "cache_read_input_tokens": 0},
        },
    }


def test_a_run_writes_the_three_files_and_a_rerun_rewrites_the_same_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The three files over the two roots drift silently without this pin: the roots by their labels, the turns kept once by uuid, the relays dropped, the copies folded, and the figures counted by hand in the expected files.

    The run says its counts in one stderr line, a rerun with nothing changed rewrites identical
    bytes, and no part file is left beside the three.
    """

    out = tmp_path / "out"
    argv = [*ROOTS, "--words", str(WORDS), "--out", str(out)]

    err = run(argv, capsys)
    first = written(out)
    run(argv, capsys)

    assert err == f"{SUMMARY}\n"
    assert tuple(first) == FILES
    assert first["hits.tsv"] == (EXPECTED / "hits.tsv").read_bytes()
    assert first["pairs.tsv"] == (EXPECTED / "pairs.tsv").read_bytes()
    labelled = ScanReport.model_validate_json((EXPECTED / "report.json").read_bytes())
    assert ScanReport.model_validate_json(first["report.json"]) == labelled.model_copy(
        update={"labels": None}
    )
    assert written(out) == first


def test_the_labelled_rerun_fills_the_label_columns_and_the_labels_check_and_holds_still_after(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The rerun with --labels completes the stage a first run without it opened: the label columns filled for the labelled rows and empty for the rest, the labels check in the report, the hit list rewritten unchanged.

    A labelled rerun then rewrites the same bytes again.
    """

    out = tmp_path / "out"
    argv = [*ROOTS, "--words", str(WORDS), "--out", str(out)]

    run(argv, capsys)
    before = written(out)
    run([*argv, "--labels", str(LABELS)], capsys)
    after = written(out)
    run([*argv, "--labels", str(LABELS)], capsys)

    assert after["hits.tsv"] == before["hits.tsv"]
    assert after["pairs.tsv"] == (EXPECTED / "pairs-labelled.tsv").read_bytes()
    assert after["report.json"] == (EXPECTED / "report.json").read_bytes()
    assert after["report.json"] != before["report.json"]
    assert written(out) == after


@pytest.mark.parametrize(
    ("header", "tail"),
    [(OWN_HEADER, OWN_TAIL), (RENAMED_HEADER, OWN_TAIL), ("", "")],
    ids=[
        "five of the reader's own columns after the nine",
        "two of the nine under the reader's own names",
        "no header row",
    ],
)
def test_a_labels_file_as_the_reader_spells_it_reads_to_the_pinned_rows_and_the_pinned_bytes(
    header: str, tail: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A labels file shaped as the reader's own files are drifts to a refusal at its first row without this: the header sets every row's width and the nine are read by position.

    So five of the reader's own columns after the nine, two of the nine under the reader's own
    names, and no header row at all each read to the pinned file's rows, and the labelled run
    over each writes the pinned bytes.
    """

    rows = [
        line
        for line in LABELS.read_text(encoding="utf-8").splitlines()
        if not line.startswith((LABEL_COMMENT, LABEL_HEADER))
    ]
    labels = tmp_path / "labels.tsv"
    labels.write_text(
        header + "".join(f"{row}{tail}\n" for row in rows), encoding="utf-8"
    )
    out = tmp_path / "out"

    run(
        [*ROOTS, "--words", str(WORDS), "--labels", str(labels), "--out", str(out)],
        capsys,
    )

    assert read_labels(labels) == read_labels(LABELS)
    assert written(out)["pairs.tsv"] == (EXPECTED / "pairs-labelled.tsv").read_bytes()
    assert written(out)["report.json"] == (EXPECTED / "report.json").read_bytes()


def test_the_report_and_stderr_carry_figures_alone_over_the_pairs_and_the_relay_rules_of_the_scripts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The planted sentence reaches the hit list's prefix column and nothing else, the two shares at 300,000 tokens are the ratios over the hand-written logs, and each relay rule drops its one turn.

    The failing share is strict, 2 of 7 (400,000 and 410,000; the reply at 300,000 below the
    line), the base rate inclusive, 8 of 18 (the same reply counted). The tagged turn and the
    subagent's turn are in the hit list and absent from the pairs. Corrected again on the next
    reader turn: 3 pairs under a next-turn.txt equal to the keywords, 2 under one word alone, 4
    under that word plus the phrases: the file is the complete vocabulary, as after.py's list.
    """

    out = tmp_path / "out"
    one_word = words_folder(tmp_path / "one", next_turn="please\n")
    complete = words_folder(
        tmp_path / "all", next_turn="please\ntoo long\nwall of text\n"
    )

    err = run([*ROOTS, "--words", str(WORDS), "--out", str(out)], capsys)
    files = written(out)
    report = report_of(out)
    hits = files["hits.tsv"].decode()
    pairs = files["pairs.tsv"].decode()
    run([*ROOTS, "--words", str(one_word), "--out", str(out)], capsys)
    under_one_word = report_of(out).counts.corrected_again
    run([*ROOTS, "--words", str(complete), "--out", str(out)], capsys)
    under_complete = report_of(out).counts.corrected_again

    assert PLANTED in hits
    assert PLANTED not in pairs
    assert PLANTED not in files["report.json"].decode()
    assert PLANTED not in err
    assert report.population == "pairs"
    assert report.context.failing_over_300k == 2 / 7
    assert report.context.all_replies_from_300k == 8 / 18
    assert report.counts.relay == Relay(
        subagent_transcript=1, sender_tag=1, role_opener=1, first_turn=1
    )
    assert (report.counts.corrected_again, under_one_word, under_complete) == (3, 2, 4)
    assert report.counts.per_keyword == [7, 1]
    assert "agent-0a" in hits
    assert "This session is being continued" in hits
    assert TAGGED not in pairs
    assert SUBAGENT not in pairs


def test_the_phrases_narrow_the_pairs_stage_and_the_keyword_tally_reads_the_marked_prefix_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phrases.txt narrower than keywords.txt selects by the marked prefix: one phrase keeps 2 of the 13 hits, one of them a first turn, so 1 pair.

    Under the long root, a keyword past the prefix's 500 characters is a hit with no phrase row,
    and a turn holding one keyword in its prefix and the other past it is one pair tallied
    [1, 0], as ctx.py tallied its terms over the prefix, where the keys column holds both.
    """

    out = tmp_path / "out"
    narrower = words_folder(tmp_path, phrases="wall of text\n")
    far = tmp_path / "far"

    narrowed = run([*ROOTS, "--words", str(narrower), "--out", str(out)], capsys)
    pairs = (out / "pairs.tsv").read_text(encoding="utf-8").splitlines()
    long = run(
        ["--root", f"long={DATA / 'long'}", "--words", str(WORDS), "--out", str(far)],
        capsys,
    )
    tallied = report_of(far).counts.per_keyword

    assert narrowed == (
        "scan: 5 logs, 21 reader turns, 13 hits, 2 phrase rows, 1 pairs, "
        "0 logs refused, 0 lines refused\n"
    )
    assert [row.split("\t")[4] for row in pairs[1:]] == ["0a010009"]
    assert long == (
        "scan: 2 logs, 4 reader turns, 2 hits, 1 phrase rows, 1 pairs, "
        "0 logs refused, 0 lines refused\n"
    )
    assert tallied == [1, 0]


def test_a_turn_seen_under_two_roots_counts_once_and_the_same_text_under_new_uuids_counts_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The walk keeps each reader turn once by its uuid across the roots: a copy of alpha's first log under another root adds no turn, no hit and no row under its label.

    The same log under rewritten uuids adds its seven turns and three hits: the dedupe is by
    uuid, not by text.
    """

    copy = tmp_path / "fresh" / "proj-one"
    copy.mkdir(parents=True)
    source = DATA / "alpha" / "proj-one" / "aaaaaaaa-1111-4111-8111-111111111111.jsonl"
    rewritten = re.sub(
        r'"uuid":"0a01', '"uuid":"0a09', source.read_text(encoding="utf-8")
    )
    (copy / source.name).write_text(rewritten, encoding="utf-8")

    same = run(
        [
            *ROOTS,
            "--root",
            f"dup={DATA / 'dup'}",
            "--words",
            str(WORDS),
            "--out",
            str(tmp_path / "same"),
        ],
        capsys,
    )
    fresh = run(
        [
            *ROOTS,
            "--root",
            f"fresh={tmp_path / 'fresh'}",
            "--words",
            str(WORDS),
            "--out",
            str(tmp_path / "new"),
        ],
        capsys,
    )

    assert same.startswith("scan: 6 logs, 21 reader turns, 13 hits, ")
    assert "\tdup\t" not in (tmp_path / "same" / "hits.tsv").read_text(encoding="utf-8")
    assert fresh.startswith("scan: 6 logs, 28 reader turns, 16 hits, ")


def test_a_root_with_no_log_scans_to_zero_counts_and_a_valid_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A root holding no log is a run like any other: exit 0, the zero counts on stderr, and the three files written, the report valid with every figure over nothing left None."""

    (tmp_path / "root" / "proj").mkdir(parents=True)
    out = tmp_path / "out"

    err = run(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--out",
            str(out),
        ],
        capsys,
    )
    report = report_of(out)

    assert (
        err
        == "scan: 0 logs, 0 reader turns, 0 hits, 0 phrase rows, 0 pairs, 0 logs refused, 0 lines refused\n"
    )
    assert tuple(written(out)) == FILES
    assert (
        report.counts.pairs,
        report.shape.paired.pairs,
        report.context.sessions,
    ) == (0, 0, 0)
    assert report.context.failing.median is None
    assert report.shape.replies.words.before is None


def test_a_log_serialized_with_spaces_reads_as_its_compact_twin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The leaf parses each line as JSON, so a log serialized with spaces after its colons and commas gives the same hit list and pairs table as the compact one; the pack's scripts matched the raw bytes and would have read no turn from it."""

    for name in ("alpha", "beta"):
        for log in sorted((DATA / name).rglob("*.jsonl")):
            spaced = tmp_path / name / log.relative_to(DATA / name)
            spaced.parent.mkdir(parents=True, exist_ok=True)
            lines = log.read_text(encoding="utf-8").splitlines()
            spaced.write_text(
                "".join(json.dumps(json.loads(line)) + "\n" for line in lines),
                encoding="utf-8",
            )
    out = tmp_path / "out"

    err = run(
        [
            "--root",
            f"alpha={tmp_path / 'alpha'}",
            "--root",
            f"beta={tmp_path / 'beta'}",
            "--words",
            str(WORDS),
            "--out",
            str(out),
        ],
        capsys,
    )

    assert err == f"{SUMMARY}\n"
    assert (out / "hits.tsv").read_bytes() == (EXPECTED / "hits.tsv").read_bytes()
    assert (out / "pairs.tsv").read_bytes() == (EXPECTED / "pairs.tsv").read_bytes()


def test_a_line_outside_the_boundary_is_refused_at_its_place_and_kind_and_the_log_s_other_lines_stand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nine lines outside the boundary, one in each way, are each refused at their line by the root's label and the log's position in the walk, never by the line's text or the log's name.

    The ways: no JSON, a user line without its uuid, a uuid that is none, a timestamp with no
    zone, a meta flag spelled as text, a usage count that is a boolean, one that is text, one
    below zero, a timestamp with a tab in it. The valid lines around them count: the hit before
    the truncated line is in the hit list, the hits the refused lines would have made are not,
    and the three files are written.
    """

    out = tmp_path / "out"

    err = run([*ROOTS, *BAD, "--words", str(WORDS), "--out", str(out)], capsys)
    hits = (out / "hits.tsv").read_text(encoding="utf-8")

    assert err.splitlines() == [
        "refused: bad: folder 2 file 1:2: json_invalid",
        "refused: bad: folder 2 file 2:1: user.uuid: Field required",
        f"refused: bad: folder 2 file 3:1: user.uuid: {FormReason.NOT_A_UUID}",
        "refused: bad: folder 2 file 3:2: user.timestamp: carries no time zone",
        "refused: bad: folder 2 file 4:1: user.isMeta: Input should be a valid boolean",
        "refused: bad: folder 2 file 4:2: other.message.usage.input_tokens: Input should be a valid integer",
        "refused: bad: folder 2 file 4:3: other.message.usage.input_tokens: Input should be a valid integer",
        "refused: bad: folder 2 file 4:4: other.message.usage.input_tokens: Input should be greater than or equal to 0",
        f"refused: bad: folder 2 file 4:5: user.timestamp: {FormReason.NOT_RFC3339}",
        "scan: 9 logs, 22 reader turns, 14 hits, 14 phrase rows, 7 pairs, 0 logs refused, 9 lines refused",
    ]
    assert tuple(written(out)) == FILES
    assert "This reply is too long." in hits
    assert "names no uuid" not in hits
    assert "uuid that is none" not in hits
    assert "no zone" not in hits
    assert "meta flag" not in hits
    assert "a tab in it" not in hits


def test_a_log_that_cannot_be_read_is_refused_by_its_place_and_the_error_s_kind_with_no_path_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dangling link and a link to itself under a valid root are each refused as one line with the label, the log's position in the walk and the system's words for the error, never its name.

    The root's path is nowhere on stderr, and the walk goes on to the other logs.
    """

    root = tmp_path / "root" / "proj"
    root.mkdir(parents=True)
    (root / "a.jsonl").symlink_to(tmp_path / "missing.jsonl")
    (root / "b.jsonl").symlink_to("b.jsonl")
    source = DATA / "beta" / "proj-three" / "cccccccc-3333-4333-8333-333333333333.jsonl"
    (root / source.name).write_bytes(source.read_bytes())

    err = run(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--out",
            str(tmp_path / "out"),
        ],
        capsys,
    )

    assert err.splitlines() == [
        "refused: gamma: folder 2 file 1: No such file or directory",
        "refused: gamma: folder 2 file 2: Too many levels of symbolic links",
        "scan: 3 logs, 4 reader turns, 2 hits, 2 phrase rows, 1 pairs, 2 logs refused, 0 lines refused",
    ]
    assert str(tmp_path) not in err


def test_a_log_whose_name_holds_a_byte_outside_utf_8_is_refused_by_its_place_and_the_kind_with_no_name_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log listed under a name with a byte outside UTF-8, read as a lone surrogate no table cell takes, is refused as one line with the label, its position in the walk and the kind, never its name; the log beside it is read and published."""

    root = tmp_path / "root" / "proj"
    root.mkdir(parents=True)
    source = DATA / "beta" / "proj-three" / "cccccccc-3333-4333-8333-333333333333.jsonl"
    (root / source.name).write_bytes(source.read_bytes())
    (root / os.fsdecode(b"12345678-zzListed\xff.jsonl")).write_bytes(
        source.read_bytes()
    )

    err = run(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--out",
            str(tmp_path / "out"),
        ],
        capsys,
    )

    assert err.splitlines() == [
        f"refused: gamma: folder 2 file 1: {hits_module.UNDECODABLE}",
        "scan: 2 logs, 4 reader turns, 2 hits, 2 phrase rows, 1 pairs, 1 logs refused, 0 lines refused",
    ]
    assert "zzListed" not in err
    for name in FILES:
        assert "zzListed" not in (tmp_path / "out" / name).read_text(encoding="utf-8")


def test_a_log_lost_between_the_walk_and_the_report_ends_the_run_by_its_place_with_no_path_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A log the walk read whole and the report stage cannot read again, removed between the two reads, ends the run on one line naming the log by its label and position and the system's words for the error, never its path or its name."""

    root = tmp_path / "root" / "proj"
    root.mkdir(parents=True)
    source = DATA / "beta" / "proj-three" / "cccccccc-3333-4333-8333-333333333333.jsonl"
    (root / source.name).write_bytes(source.read_bytes())
    reading = run_module.read_log

    def vanishing(path: Path, reader: object) -> object:
        path.unlink()
        return reading(path, reader)

    monkeypatch.setattr(run_module, "read_log", vanishing)

    line = ended(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--out",
            str(tmp_path / "out"),
        ],
        capsys,
    )

    assert line == "scan: gamma: folder 2 file 1: No such file or directory"
    assert str(tmp_path) not in line


def test_a_folder_the_walk_cannot_list_ends_the_run_by_its_place_with_no_path_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder under the root that cannot be listed ends the run on one line naming it by its label and position in the walk and the system's words for the error, never its path or its name.

    The folder goes missing between the walk's listing of its parent and its descent into it,
    removed while the log beside it is read; a permission bit would be read through by a root
    run, so none is used.
    """

    project = tmp_path / "root" / "proj"
    nested = project / "sub"
    nested.mkdir(parents=True)
    source = DATA / "beta" / "proj-three" / "cccccccc-3333-4333-8333-333333333333.jsonl"
    (project / source.name).write_bytes(source.read_bytes())
    (nested / source.name).write_bytes(source.read_bytes())
    reading = hits_module.read_log

    def removing(path: Path, reader: object) -> object:
        shutil.rmtree(nested, ignore_errors=True)
        return reading(path, reader)

    monkeypatch.setattr(hits_module, "read_log", removing)

    line = ended(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--out",
            str(tmp_path / "out"),
        ],
        capsys,
    )

    assert line == "scan: gamma: folder 3: No such file or directory"
    assert str(tmp_path) not in line


def test_a_prose_share_past_one_is_written_as_the_pack_s_ratio_gives_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cell's words are counted apart from the pipes it is glued to: three rows of two thirteen-word cells count 78 prose words over 77 whitespace words, written as 78/77, where a share bounded at one would have ended the run."""

    root = a_root(
        tmp_path,
        "root",
        [
            a_turn(1, "2026-03-02T09:00:00.000Z", "Make the table."),
            a_reply(2, "2026-03-02T09:00:05.000Z", WIDE_CELLS, 1000),
            a_turn(3, "2026-03-02T09:01:00.000Z", "Too long, one word."),
            a_reply(4, "2026-03-02T09:01:05.000Z", "Done.", 1100),
        ],
    )
    out = tmp_path / "out"

    run(
        ["--root", f"gamma={root}", "--words", str(WORDS), "--out", str(out)],
        capsys,
    )

    assert tuple(written(out)) == FILES
    assert report_of(out).shape.paired.prose_share_before == 78 / 77


@pytest.mark.parametrize(
    ("text", "split"),
    [
        ("- a b c d e f g h\n\n  i j k l m n o p", ProseSplit(17, 16, 0, 0)),
        ("- a b c d e f g h\n- i j k l m n o p", ProseSplit(18, 0, 16, 0)),
    ],
    ids=["one-loose-item", "two-items"],
)
def test_an_item_s_words_are_summed_over_its_paragraphs_before_the_prose_rule(
    text: str, split: ProseSplit
) -> None:
    """A loose item of two eight-word paragraphs is one sixteen-word item and prose under the fifteen-word rule, where the same words as two items are device: the rule reads the item CommonMark gives, not each paragraph run."""

    assert prose_split(text) == split


@pytest.mark.parametrize(
    ("files", "lists", "argv", "text"),
    [
        (
            {"labels.tsv": HEADER + LABEL.rsplit("\t", 1)[0] + "\n"},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 2: 8 columns, not the 9 of a labels row",
        ),
        (
            {"labels.tsv": HEADER + LABEL.rstrip("\n") + "\tan extra note\n"},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 2: 10 columns, not the 9 of a labels row",
        ),
        (
            {
                "labels.tsv": OWN_HEADER
                + OWN_LABEL.replace("example aside", "example\taside")
            },
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 2: 15 columns, not the 14 of a labels row",
        ),
        (
            {"labels.tsv": OWN_HEADER + OWN_LABEL.rsplit("\t", 1)[0] + "\n"},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 2: 13 columns, not the 14 of a labels row",
        ),
        (
            {"labels.tsv": LABEL.rstrip("\n") + "\tan extra note\n"},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 1: 10 columns, not the 9 of a labels row",
        ),
        (
            {"labels.tsv": HEADER + LABEL + HEADER},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 3: turn_idx: not a non-negative integer",
        ),
        (
            {"labels.tsv": HEADER + LABEL.replace("\t2\t", "\tx\t")},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 2: turn_idx: not a non-negative integer",
        ),
        (
            {"labels.tsv": HEADER + LABEL.replace("\t2\t", "\t" + "1" * 17 + "\t")},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 2: turn_idx: Input should be less than or equal to 9007199254740992",
        ),
        (
            {"labels.tsv": HEADER + LABEL + LABEL},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: line 3: the key of line 2 again",
        ),
        (
            {"labels.tsv": b"\xff\xfe"},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/labels.tsv"],
            "argument --labels: not UTF-8",
        ),
        (
            {},
            {},
            [*ROOTS, "--words", "{tmp}/words", "--labels", "{tmp}/absent.tsv"],
            "argument --labels: No such file or directory",
        ),
        (
            {},
            {"keywords": None},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: no keywords.txt in the folder",
        ),
        (
            {},
            {"phrases": None},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: no phrases.txt in the folder",
        ),
        (
            {},
            {"next_turn": None},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: no next-turn.txt in the folder",
        ),
        (
            {},
            {"keywords": "too long\nToo Long\n", "next_turn": None},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: no next-turn.txt in the folder",
        ),
        (
            {"a-file": "not a folder\n"},
            {},
            [*ROOTS, "--words", "{tmp}/a-file"],
            "argument --words: names no folder",
        ),
        (
            {},
            {},
            [*ROOTS, "--words", "{tmp}/nowhere"],
            "argument --words: names no folder",
        ),
        (
            {},
            {"keywords": "\n"},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: keywords.txt: holds no term",
        ),
        (
            {},
            {"keywords": "too long\nToo Long\n"},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: keywords.txt:2: the term of line 1 again",
        ),
        (
            {},
            {"phrases": "too, long\n"},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: phrases.txt:1: a term holds a tab or a comma",
        ),
        (
            {},
            {"next_turn": b"\xff\xfe"},
            [*ROOTS, "--words", "{tmp}/words"],
            "argument --words: next-turn.txt: not UTF-8",
        ),
        (
            {},
            {},
            ["--root", "{tmp}/alpha", "--words", "{tmp}/words"],
            "--root 1: no = between the label and the path",
        ),
        (
            {},
            {},
            [*ROOTS, "--root", "Gamma={tmp}", "--words", "{tmp}/words"],
            "--root 3: the label is not a word of lowercase letters, digits, dashes and underscores",
        ),
        (
            {},
            {},
            ["--root", "alpha=", "--words", "{tmp}/words"],
            "--root alpha: no path after the =",
        ),
        (
            {},
            {},
            ["--root", "alpha={tmp}/nowhere", "--words", "{tmp}/words"],
            "--root alpha: names no folder",
        ),
        (
            {},
            {},
            [*ROOTS, "--root", f"alpha={DATA / 'beta'}", "--words", "{tmp}/words"],
            "--root alpha: given twice",
        ),
    ],
    ids=[
        "a labels row of eight columns",
        "a labels row of ten columns",
        "a labels row one wider than its fourteen-column header, a tab inside a field",
        "a labels row one narrower than its fourteen-column header",
        "a labels row of ten columns with no header",
        "a second header row, a labels row the reader refuses at its count",
        "a labels row whose turn_idx is no integer",
        "a labels row whose turn_idx has more digits than the largest count",
        "a labels row naming a key twice",
        "a labels file that is not UTF-8",
        "a labels file that is not there",
        "a words folder without keywords.txt",
        "a words folder without phrases.txt",
        "a words folder without next-turn.txt",
        "a words folder without next-turn.txt and a bad keywords.txt, the missing one said first",
        "a words folder that is a file",
        "a words folder that is not there",
        "an empty keywords.txt",
        "a term given twice",
        "a term holding a comma",
        "a next-turn.txt that is not UTF-8",
        "a root with no label",
        "a root whose label is no word",
        "a root with an empty path",
        "a root naming no folder",
        "a label given twice",
    ],
)
def test_a_bad_input_is_refused_at_the_command_line_by_place_and_kind_and_nothing_is_written(
    files: dict[str, str | bytes],
    lists: dict[str, str | bytes | None],
    argv: list[str],
    text: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each bad input is refused before any log is read: exit 2, a line naming the flag, the file's fixed name, the line and the kind, never the file's text, its path or a root's path, nothing under --out.

    The inputs: a labels row of the wrong width either way under the nine-column header and
    under a fourteen-column one, a ten-column row with no header, a second header row, a row
    outside its contract, a key given twice, a labels file not UTF-8 or not there, a words
    folder missing one of its three files (said before any is read), a words folder that is a
    file or not there, a term list empty, repeating a term, holding a comma or not UTF-8, a root
    without a label, with a label that is no word, with an empty path, naming no folder, and a
    label given twice.
    """

    for name, content in files.items():
        if isinstance(content, bytes):
            (tmp_path / name).write_bytes(content)
        else:
            (tmp_path / name).write_text(content, encoding="utf-8")
    words_folder(tmp_path, **lists)
    out = tmp_path / "out"
    given = [part.replace("{tmp}", str(tmp_path)) for part in argv]

    err = refused([*given, "--out", str(out)], capsys)

    assert text in err
    assert not out.exists()
    assert str(tmp_path) not in err


@pytest.mark.parametrize("width", [2, 8])
def test_a_header_narrower_than_the_nine_is_refused_by_place_before_its_rows_are_read(
    width: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A header of two to eight columns over rows of its width passed the width check and the positional read then crashed with a traceback naming paths: the header is refused by its line and both counts, exit 2, one line, no traceback."""

    header = "\t".join(HEADER.split("\t")[:width])
    row = "\t".join(LABEL.split("\t")[:width])
    labels = tmp_path / "labels.tsv"
    labels.write_text(f"{header}\n{row}\n", encoding="utf-8")
    out = tmp_path / "out"

    err = refused(
        [*ROOTS, "--words", str(WORDS), "--labels", str(labels), "--out", str(out)],
        capsys,
    )

    assert err.endswith(
        f"argument --labels: line 1: {width} columns, fewer than the 9 of a labels header\n"
    )
    assert "Traceback" not in err
    assert not out.exists()
    assert str(tmp_path) not in err


def test_a_words_file_that_is_a_link_to_itself_is_refused_by_the_flag_the_name_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phrases.txt that is a symlink to itself is the flag's refusal by the fixed name and the errno's words, never read as missing: pathlib read a loop as nothing there, and the scan once said no phrases.txt in the folder.

    The one case kept of the scan's own boundary branch, the fixed file name on a probe the system
    refuses, which no other command's smoke reaches.
    """

    words_folder(tmp_path)
    (tmp_path / "words" / "phrases.txt").unlink()
    (tmp_path / "words" / "phrases.txt").symlink_to("phrases.txt")

    err = refused(
        [*ROOTS, "--words", f"{tmp_path}/words", "--out", str(tmp_path / "out")], capsys
    )

    assert f"argument --words: phrases.txt: {os.strerror(errno.ELOOP)}" in err
    assert str(tmp_path) not in err and "Traceback" not in err


def test_an_out_where_git_would_track_it_is_refused_as_the_other_commands_refuse_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The scan writes measured data, so its --out goes through the guard every output of the tree goes through: a folder under the tracked test data is refused at the parse, in the guard's words.

    Not a folder named out, which the managed ignore rules let through.
    """

    out = DATA / "scan-out"

    err = refused([*ROOTS, "--words", str(WORDS), "--out", str(out)], capsys)

    assert "where git would track it" in err
    assert not out.exists()


def test_the_help_names_the_flags_and_the_chain(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The leaf's surface: the four flags with their metavars, the three word files by name, which the help wraps at a hyphen, and the three output files in the chain's order."""

    with pytest.raises(SystemExit) as left:
        build_parser().parse_args(["audit", "scan", "--help"])
    out = capsys.readouterr().out

    assert left.value.code == 0
    assert all(
        flag in out
        for flag in (
            "--root LABEL=PATH",
            "--words DIR",
            "--log-format NAME",
            "--relay-patterns FILE",
            "--labels FILE",
            "--out DIR",
        )
    )
    rejoined = re.sub(r"-\n\s+", "-", out)
    assert all(
        name in rejoined for name in ("keywords.txt", "phrases.txt", "next-turn.txt")
    )
    assert out.index("hits.tsv") < out.index("pairs.tsv") < out.index("report.json")


@pytest.mark.parametrize(
    "field", ["input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"]
)
def test_a_usage_count_past_the_safe_count_is_refused_at_the_field(field: str) -> None:
    """A usage count is the one Count of the contracts: an integer past 2**53, which no JSON reader holds exactly and no float carries, is refused at the field by kind, and the bound itself is admitted.

    The scan's records once declared a Count of their own without the bound, so
    Usage(input_tokens=2**53 + 1) was admitted while the survey's counts refused it.
    """

    with pytest.raises(RefusalError) as refusal:
        Usage.model_validate({field: 2**53 + 1})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["type"]) == ((field,), "less_than_equal")
    assert getattr(Usage.model_validate({field: 2**53}), field) == 2**53


@pytest.mark.parametrize("width", [4_300, 4_301])
def test_a_zero_padded_turn_idx_reads_as_its_count_whatever_its_width(
    width: int, tmp_path: Path
) -> None:
    """A labels row whose turn_idx is zero-padded to 4,300 or 4,301 digits reads to the same rows as the plain file: the reader drops the zeros before the conversion.

    Converted whole, 4,300 digits read and 4,301 met the interpreter's digit limit, refused as an
    invalid labels_file value with no line and no column.
    """

    padded = tmp_path / "labels.tsv"
    lines = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if line.startswith((LABEL_COMMENT, LABEL_HEADER)):
            lines.append(line)
            continue

        cells = line.split("\t")
        cells[5] = cells[5].rjust(width, "0")
        lines.append("\t".join(cells))
    padded.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    assert read_labels(padded) == read_labels(LABELS)


def test_a_usage_whose_fields_sum_past_the_safe_count_is_refused_at_the_first_field() -> (
    None
):
    """Three usage counts each within the bound whose sum is past it are refused at input_tokens with the rule's sentence, since the sum is the context size every reader of the usage computes and must be a count itself.

    Admitted, the sum reached Distribution.most as a count past the bound, and the command
    printed pydantic's error with the value.
    """

    with pytest.raises(RefusalError) as refusal:
        validated({"input_tokens": 2**53, "cache_read_input_tokens": 1}, Usage)

    assert refusal.value.problems() == [
        "input_tokens: sums its token fields past the largest count"
    ]
    assert Usage.model_validate(
        {"input_tokens": 2**53 - 1, "cache_read_input_tokens": 1}
    )


def test_a_log_line_whose_usage_sums_past_the_safe_count_is_refused_at_its_place_and_kind_with_no_value_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reply whose usage fields are each a count but sum past the largest count is refused at its line by the root's label, the log's position, the field and the rule's sentence, the other lines standing and the run ending clean.

    Admitted, the sum reached Distribution.most and the command ended at exit 1 on pydantic's raw
    error, the value in it.
    """

    source = DATA / "alpha" / "proj-two" / "bbbbbbbb-2222-4222-8222-222222222222.jsonl"
    lines = source.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["message"]["usage"] = {
        "input_tokens": 2**53,
        "cache_read_input_tokens": 1,
        "cache_creation_input_tokens": 0,
    }
    lines[1] = json.dumps(record, separators=(",", ":"))
    root = tmp_path / "root" / "proj"
    root.mkdir(parents=True)
    (root / source.name).write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf-8"
    )
    out = tmp_path / "out"

    err = run(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--out",
            str(out),
        ],
        capsys,
    )

    assert err.splitlines()[0] == (
        "refused: gamma: folder 2 file 1:2: other.message.usage.input_tokens: sums its token fields past the largest count"
    )
    assert err.splitlines()[-1].endswith("0 logs refused, 1 lines refused")
    assert str(2**53) not in err and str(2**53 + 1) not in err
    assert tuple(written(out)) == FILES
